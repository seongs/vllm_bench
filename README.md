# vllm_bench

RBLN NPU 에서 LLM 을 컴파일 → `vllm serve` 로 띄움 → `vllm bench serve` 로 벤치마크 → 종료
사이클을 한 YAML 매트릭스로 자동화합니다. 결과는 한 실행마다 새로운 `.xlsx`
파일에 행 단위로 누적됩니다.

## 흐름

```
YAML 매트릭스
   │  (각 필드의 list 값은 cartesian 으로 자동 전개, skip_when 으로 필터)
   ▼
같은 compile 키 자동 그룹핑
   │
   ├─ 1) optimum-rbln 컴파일 (디스크 캐시 hit 면 스킵)
   ├─ 2) vllm serve <compiled_dir> --port 8000  (백그라운드, /v1/models 헬스체크)
   ├─ 3) vllm bench serve … (그 compile 에 속한 bench 케이스 순차 실행)
   └─ 4) 서빙 SIGTERM → (실패시 SIGKILL) → NPU 자원 정리
```

## 요구사항

- Python 3.10+
- `optimum-rbln`, `vllm-rbln` , `rebel-compiler` 가 설치돼 있고 `vllm serve` / `vllm bench serve` 가 동작하는 환경
- Python 패키지: `pyyaml`, `requests`, `openpyxl`

```bash
pip install pyyaml requests openpyxl
```

## 빠른 시작

```bash
git clone https://github.com/seongs/vllm_bench.git
cd vllm_bench

# config.yaml 을 입맛대로 수정 후
python3 run_vllm_bench.py --config config.yaml
```

### aiperf(genai-perf) 백엔드 (선택)

`vllm bench serve` 대신 NVIDIA `genai-perf` 를 Docker 안에서 돌려 같은 사이클로 벤치마크할 수 있습니다.

```bash
# config_aiperf.yaml 의 aiperf.image / served_model_name / tokenizer 확인 후
python3 run_aiperf.py --config config_aiperf.yaml
```

핵심 동작:
- `run_vllm_bench.py` 의 compile / serve / sweep / skip_when 로직을 그대로 import 해서 씁니다.
- `vllm serve` 에 `--served-model-name <aiperf.served_model_name>` 을 자동 부여하고, 매 사이클 `/v1/models` 로 **실제 등록된 ID** 를 다시 가져와 genai-perf 의 `--model` 로 넘깁니다 (vllm-rbln 일부 빌드에서 `--served-model-name` 이 무시되는 케이스 방어).
- bench 단계는 다음과 같이 바뀝니다 (`service_kind: openai` 기준).
  ```
  docker run --rm --net=host \
    -v <host_artifact_dir>:/workspace/aiperf_artifacts \
    -e HF_TOKEN=... \
    <image> \
    genai-perf profile \
      --model <id from /v1/models> --tokenizer <hf_id> \
      --service-kind openai --endpoint-type chat \
      --url localhost:<port> --streaming \
      --concurrency <max_concurrency> --request-count <num_prompts> \
      --synthetic-input-tokens-mean <random_input_len> --synthetic-input-tokens-stddev 0 \
      --output-tokens-mean <random_output_len> --output-tokens-stddev 0 \
      --extra-inputs max_tokens:<random_output_len> \
      --extra-inputs ignore_eos:true \
      --artifact-dir <cont_run_dir>
  ```
  - `--output-tokens-mean-deterministic` 은 `service_kind` 가 `triton`/`tensorrtllm_engine` 일 때만 자동으로 붙습니다 (OpenAI 계열은 미지원).
  - OpenAI 계열에서는 `aiperf.force_output_tokens: true` (기본값) 이면 위처럼 `max_tokens` + `ignore_eos` 를 request body 에 주입해 출력 길이를 강제합니다 (vllm 확장).
  - bench 사이에 자동으로 `aiperf.inter_bench_sleep_s` (기본 10초) 휴식 + 실패 시 `aiperf.bench_retries` (기본 1회) 재시도.
- 결과는 컨테이너가 내려놓은 `profile_export_genai_perf.json` 을 파싱해 `aiperf_results_<타임스탬프>.xlsx` 한 줄에 적습니다 (`request_throughput`, `output_token_throughput`, `ttft_*`, `itl_*`, `request_latency_*`, `input_seq_len_avg`, `output_seq_len_avg` 등).

config 파라미터 매핑:

| run_vllm_bench (vllm bench) | run_aiperf (genai-perf) |
|---|---|
| `random_input_len` | `--synthetic-input-tokens-mean` (stddev 0) |
| `random_output_len` | `--output-tokens-mean` (stddev 0) + `max_tokens`/`ignore_eos` 주입 |
| `num_prompts` | `--request-count` |
| `max_concurrency` | `--concurrency` |

#### HF_TOKEN

gated tokenizer (예: `meta-llama/...`) 라면 토큰이 필요합니다. 우선순위 (위쪽이 우선):

1. `aiperf.hf_token: hf_...` — config 에 직접 (git 커밋 주의)
2. `aiperf.hf_token_file: /path/to/token` — 파일에서 읽기
3. 환경변수 — 기본 `HF_TOKEN`, `aiperf.hf_token_env` 로 변수명 변경 가능

세 군데 모두 없으면 시작 시 경고 한 줄을 띄웁니다.

#### use_server_token_count (선택)

genai-perf 가 응답 텍스트를 재토크나이즈하는 대신 서버의 `usage.completion_tokens` 를 그대로 쓰게 하려면:

```yaml
aiperf:
  use_server_token_count: true
```

자동으로 `--use-server-token-count` 와 (스트리밍이면) `--extra-inputs stream_options:{"include_usage":true}` 가 같이 붙습니다. 단, 이 플래그는 비교적 최근 genai-perf 버전에서만 지원됩니다 (`tritonserver:25.01-py3-sdk` 에 들어있는 0.0.10 에는 없음). 미지원 버전이면 bench 가 `unrecognized arguments` 로 실패하므로 그땐 false 로 두거나 SDK 이미지 태그를 더 새 걸로 올리세요.

#### 그 외 확장 인자

- `aiperf.aiperf_extra` — `genai-perf profile` 에 임의 인자 추가
- `aiperf.vllm_serve_extra` — `vllm serve` 에 임의 인자 추가
- `aiperf.docker_extra` — `docker run` 자체에 옵션 추가

### PPT 리포트 생성 (선택)

벤치 끝난 뒤 결과 엑셀을 metric 별 슬라이드로 묶고 싶을 때.

```bash
pip install matplotlib python-pptx pandas openpyxl
python3 make_pptx.py --xlsx aiperf_results_20260518_154432.xlsx
# → aiperf_results_20260518_154432.pptx 생성

# 출력/제목 지정
python3 make_pptx.py \
  --xlsx aiperf_results_xxx.xlsx \
  --output report.pptx \
  --title "Llama 3.1 8B aiperf sweep"
```

각 metric (request_throughput / output_token_throughput / ttft_* / itl_* / request_latency_*) 마다 슬라이드 1장:
- **X = `max_concurrency`** (값이 2종 이상이면 log2 스케일)
- **Y = 해당 metric**
- **선** = (compile group `b<batch>_tp<tp>_s<seq>`) × (`in<in>/out<out>`)
  - 색은 compile group, 마커는 (in,out)

`results_*.xlsx` (vllm bench) 와 `aiperf_results_*.xlsx` (aiperf) 둘 다 자동 인식합니다 — 채워진 컬럼만 그립니다. 어떤 metric 을 슬라이드로 만들지는 `make_pptx.py:25` 의 `METRICS` 리스트에서 조정.

### 웹 UI (선택)

같은 기능을 브라우저에서 쓰고 싶으면 Streamlit UI 를 띄울 수 있습니다.

```bash
pip install streamlit pandas plotly
streamlit run app.py
```

탭 3개:
- **Config** — `config.yaml` 을 편집/저장하고 sweep 매트릭스를 dry-run 프리뷰 (실행될 조합 + skip 사유 표).
- **Run** — Start 누르면 `run_vllm_bench.py` 가 subprocess 로 실행되고 로그가 실시간으로 스트림됩니다. Stop 으로 중간 종료 가능.
- **Results** — `results_*.xlsx` 들을 다중 선택해서 한 표로 합쳐 보고, status/model/tp/batch 로 필터, X/Y/색 축 골라 그래프 (Plotly).

CLI 와 같은 코드(`run_vllm_bench.py`)를 그대로 호출하므로 두 진입점 결과가 동일합니다.

실행이 끝나면 작업 디렉터리에 다음이 생깁니다.

- `results_<YYYYMMDD>_<HHMMSS>.xlsx` — 이번 실행의 모든 bench 결과
- `compiled_models/<modelname>_b<batch>_s<seq>_tp<tp>_<hash>/` — 캐시된 컴파일 결과 (다음 실행에서 재사용)
- `bench_raw/bench_<...>.json` — `vllm bench serve` 가 떨군 raw JSON
- `serve_logs/serve_<...>.log` — 그 사이클의 `vllm serve` 로그

## config.yaml

전역 설정:

| 키 | 기본값 | 설명 |
|---|---|---|
| `result_xlsx` | `results.xlsx` | 결과 엑셀의 base 이름. 실제 파일은 `<stem>_<타임스탬프><ext>` |
| `compile_root` | `compiled_models` | 컴파일 결과를 모아둘 루트 |
| `bench_result_dir` | `bench_raw` | `vllm bench serve` JSON 보관 경로 |
| `serve_port` | `8000` | `vllm serve` 포트 |
| `serve_ready_timeout` | `1800` | 서빙 ready 대기 최대 시간(초) |
| `bench_timeout` | `3600` | bench 한 번의 최대 실행 시간(초) |

### experiment 한 개

```yaml
experiments:
  - name: llama31-8b-tp8-b1
    compile:
      model_id: meta-llama/Llama-3.1-8B-Instruct
      rbln_batch_size: 1
      rbln_max_seq_len: 8192
      rbln_tensor_parallel_size: 8
      extra_compile_kwargs:           # optional, dict 통째로 캐시 키에 포함
        rbln_attn_impl: flash_attn
        rbln_kvcache_partition_len: 4096
    bench:
      - random_input_len: 1024
        random_output_len: 128
        num_prompts: 100
        max_concurrency: 1
```

### Sweep — 어느 필드든 list 가능

`compile` / `bench` 의 어떤 필드든 list 를 주면 cartesian 으로 자동 전개됩니다.
같은 compile 키(=같은 디렉터리 이름) 가 나오는 조합은 자동으로 묶여서 컴파일/서빙은 한 번만 수행하고, 그 안의 모든 bench 케이스를 순차 실행합니다.

```yaml
- name: llama31-8b-sweep
  compile:
    model_id: meta-llama/Llama-3.1-8B-Instruct
    rbln_batch_size: [1, 4, 8]
    rbln_max_seq_len: [8192, 16384]
    rbln_tensor_parallel_size: [4, 8]
    extra_compile_kwargs:
      rbln_attn_impl: flash_attn
      rbln_kvcache_partition_len: 4096
  bench:
    random_input_len: [512, 1024]
    random_output_len: [128, 512]
    num_prompts: 100
    max_concurrency: [1, 4, 8]
  skip_when:
    - "max_concurrency > rbln_batch_size"
    - "random_input_len + random_output_len > rbln_max_seq_len"
```

`bench` 는 dict (위처럼 sweep) 또는 list-of-dict (각 항목이 개별 sweep) 둘 다 허용합니다.

### skip_when

각 식은 Python 표현식으로 평가되며 변수는 compile/bench 필드명을 그대로 사용합니다.
하나라도 True 인 조합은 실행 전에 스킵되고 사유가 로그에 찍힙니다.

자주 쓰는 패턴:

```yaml
skip_when:
  - "max_concurrency > rbln_batch_size"                       # 배치 초과 동시성
  - "random_input_len + random_output_len > rbln_max_seq_len" # 시퀀스 초과
  - "num_prompts < max_concurrency"                           # 프롬프트 부족
```

## 결과 엑셀 컬럼

`run_vllm_bench.py:28` 의 `COLUMNS` 가 헤더입니다. 핵심:

- 입력: `experiment`, `model_id`, `rbln_batch_size`, `rbln_max_seq_len`, `rbln_tensor_parallel_size`, `extra_compile_kwargs`, `random_input_len`, `random_output_len`, `num_prompts`, `max_concurrency`
- 결과: `duration_s`, `completed`, `total_input_tokens`, `total_output_tokens`, `request_throughput`, `output_throughput`, `total_token_throughput`
- 지연(ms): `mean/median/p99` × `ttft / itl / tpot / e2el`
- 메타: `compiled_dir`, `bench_json` (raw JSON 경로), `status` (`ok` / `compile_error` / `serve_error` / `bench_error`), `error`

실패한 케이스도 상태 코드와 에러 메시지가 한 행으로 기록되므로 어떤 조합이 빠졌는지 파악하기 쉽습니다.

## 컴파일 캐시

컴파일 디렉터리 이름은 `<model_basename>_b<batch>_s<seq>_tp<tp>_<extra_hash>` 입니다.
`extra_compile_kwargs` 도 해시에 포함되므로 attention impl 이나 kv partition 길이가 바뀌면 자동으로 새 디렉터리가 만들어집니다. 동일 키가 들어오면 컴파일을 건너뛰고 그대로 서빙합니다.

지우고 싶을 땐 디렉터리만 삭제하면 됩니다 — `compiled_models/` 전체가 `.gitignore` 에 들어 있어 repo 에는 영향 없습니다.

## 트러블슈팅

- **`vllm serve` 가 ready 안 됨** — `serve_logs/serve_*.log` 를 먼저 확인하세요. RBLN 디바이스 점유 충돌이 흔한 원인입니다.
- **이전 서빙이 살아있어서 포트 충돌** — `pkill -f 'vllm serve'` 후 재실행.
- **NPU 가 다음 사이클에서 안 풀림** — 종료 후 `sleep 5` 가 있으나 부족하면 `stop_serve` (`run_vllm_bench.py:165`) 의 대기 시간을 늘리세요.
- **aiperf 가 OpenAI 모델 404** — vllm 의 실제 등록 ID 와 genai-perf `--model` 이 안 맞을 때. `run_aiperf.py` 는 매 사이클 `/v1/models` 로 다시 가져가지만, 수동으로 돌릴 땐 먼저 `curl http://localhost:8000/v1/models` 로 확인하세요.
- **aiperf: gated repo 401** — `HF_TOKEN` 미설정. 위 [HF_TOKEN](#hf_token) 참고.
