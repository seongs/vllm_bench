#!/usr/bin/env python3
"""Compile -> vllm serve -> genai-perf(aiperf) in Docker -> kill 사이클.

run_benchmark.py 의 compile/serve/sweep 로직을 그대로 재사용하고
bench 단계만 Docker 안의 `genai-perf profile` 로 갈아끼웠다.

사용:
    python3 run_aiperf.py --config config_aiperf.yaml
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests
import yaml
from openpyxl import Workbook, load_workbook

from run_vllm_bench import (
    compile_dir_for,
    compile_model,
    is_compiled,
    log,
    plan_experiment,
    start_serve,
    stop_serve,
    wait_for_serve,
)


def get_served_model_id(port: int) -> str:
    """vllm 의 /v1/models 에서 실제 등록된 첫 번째 모델 ID 를 가져온다.

    --served-model-name 이 우리가 준 값과 다르게(또는 무시되어) 등록되더라도
    그 ID 를 genai-perf 의 --model 로 넣어 404 를 막는다.
    """
    r = requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=10)
    r.raise_for_status()
    data = r.json().get("data") or []
    if not data:
        raise RuntimeError(f"/v1/models on port {port} returned no models")
    return data[0]["id"]


# Excel 컬럼. genai-perf 의 지표 이름을 따라간다.
COLUMNS = [
    "timestamp",
    "experiment",
    "model_id",
    "rbln_batch_size",
    "rbln_max_seq_len",
    "rbln_tensor_parallel_size",
    "extra_compile_kwargs",
    "random_input_len",
    "random_output_len",
    "num_prompts",
    "max_concurrency",
    # genai-perf summary
    "request_throughput",            # req/s
    "output_token_throughput",       # tok/s
    "ttft_avg",
    "ttft_p50",
    "ttft_p90",
    "ttft_p99",
    "itl_avg",
    "itl_p50",
    "itl_p90",
    "itl_p99",
    "request_latency_avg",
    "request_latency_p50",
    "request_latency_p90",
    "request_latency_p99",
    "input_seq_len_avg",
    "output_seq_len_avg",
    "compiled_dir",
    "artifact_dir",
    "summary_json",
    "status",
    "error",
]


# ---------- aiperf bench ----------

# genai-perf 의 metric key -> (그룹명, 어떤 stat 들을 뽑을지)
# 1) throughput 류: avg 값만
# 2) latency 류: avg + percentiles
_METRIC_MAP = {
    "request_throughput":      ("request_throughput", ["avg"]),
    "output_token_throughput": ("output_token_throughput", ["avg"]),
    "time_to_first_token":     ("ttft", ["avg", "p50", "p90", "p99"]),
    "inter_token_latency":     ("itl", ["avg", "p50", "p90", "p99"]),
    "request_latency":         ("request_latency", ["avg", "p50", "p90", "p99"]),
    "input_sequence_length":   ("input_seq_len_avg", ["avg"]),
    "output_sequence_length":  ("output_seq_len_avg", ["avg"]),
}


def extract_aiperf_metrics(summary: dict) -> dict:
    """genai-perf 의 *_genai_perf.json 에서 우리가 보고 싶은 값만 평탄화."""
    out: dict[str, Any] = {}
    for src_key, (out_prefix, stats) in _METRIC_MAP.items():
        block = summary.get(src_key)
        if not isinstance(block, dict):
            continue
        for s in stats:
            v = block.get(s)
            if v is None:
                # genai-perf 일부 버전은 'p50' 대신 'p50_value' 같은 키 사용
                v = block.get(f"{s}_value")
            if s == "avg":
                out[out_prefix if stats == ["avg"] else f"{out_prefix}_avg"] = v
            else:
                out[f"{out_prefix}_{s}"] = v
    return out


def run_aiperf(
    aiperf_cfg: dict,
    bench_cfg: dict,
    artifact_root: Path,
    timeout: int,
    served_model_name: str | None = None,
) -> tuple[Path, dict]:
    """Docker 로 genai-perf 한 번 돌리고 (artifact_dir, summary) 반환."""
    artifact_root.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = (
        f"in{bench_cfg['random_input_len']}"
        f"_out{bench_cfg['random_output_len']}"
        f"_n{bench_cfg['num_prompts']}"
        f"_c{bench_cfg['max_concurrency']}"
        f"_{ts}"
    )
    host_artifact_root = artifact_root.resolve()
    host_run_dir = host_artifact_root / run_name
    host_run_dir.mkdir(parents=True, exist_ok=True)

    cont_artifact_root = "/workspace/aiperf_artifacts"
    cont_run_dir = f"{cont_artifact_root}/{run_name}"

    docker_cmd: list[str] = [
        "docker", "run", "--rm", "--net=host",
        "-v", f"{host_artifact_root}:{cont_artifact_root}",
    ]
    # HuggingFace token 결정 우선순위:
    #   1) aiperf.hf_token (config 에 직접)
    #   2) aiperf.hf_token_file (파일 경로)
    #   3) os.environ[hf_token_env or "HF_TOKEN"]
    hf_token = aiperf_cfg.get("hf_token")
    if not hf_token and aiperf_cfg.get("hf_token_file"):
        try:
            hf_token = Path(aiperf_cfg["hf_token_file"]).read_text().strip()
        except OSError:
            hf_token = None
    if not hf_token:
        hf_env = aiperf_cfg.get("hf_token_env") or "HF_TOKEN"
        hf_token = os.environ.get(hf_env)
    if hf_token:
        docker_cmd += ["-e", f"HF_TOKEN={hf_token}"]
    # HF 캐시 마운트 (선택)
    hf_cache = aiperf_cfg.get("hf_cache_host")
    if hf_cache:
        docker_cmd += ["-v", f"{hf_cache}:/root/.cache/huggingface"]
    # 추가 docker 옵션 (옵션 리스트)
    for opt in aiperf_cfg.get("docker_extra") or []:
        docker_cmd.append(str(opt))
    docker_cmd.append(aiperf_cfg["image"])

    service_kind = aiperf_cfg.get("service_kind", "openai")
    model_for_request = served_model_name or aiperf_cfg["served_model_name"]
    gp_cmd: list[str] = [
        "genai-perf", "profile",
        "--model", model_for_request,
        "--tokenizer", aiperf_cfg["tokenizer"],
        "--service-kind", service_kind,
        "--endpoint-type", aiperf_cfg.get("endpoint_type", "chat"),
        "--url", aiperf_cfg.get("url", "localhost:8000"),
        "--concurrency", str(bench_cfg["max_concurrency"]),
        "--request-count", str(bench_cfg["num_prompts"]),
        "--synthetic-input-tokens-mean", str(bench_cfg["random_input_len"]),
        "--synthetic-input-tokens-stddev", "0",
        "--output-tokens-mean", str(bench_cfg["random_output_len"]),
        "--output-tokens-stddev", "0",
        "--artifact-dir", cont_run_dir,
    ]
    # genai-perf: --output-tokens-mean-deterministic 은 triton/tensorrtllm 에서만 됨.
    # OpenAI 계열은 request body 에 max_tokens / ignore_eos 를 직접 주입해서
    # 출력 길이를 정확히 random_output_len 으로 강제한다 (vllm 확장).
    if service_kind in {"triton", "tensorrtllm_engine"}:
        gp_cmd.append("--output-tokens-mean-deterministic")
    elif aiperf_cfg.get("force_output_tokens", True):
        gp_cmd += [
            "--extra-inputs", f"max_tokens:{bench_cfg['random_output_len']}",
            "--extra-inputs", "ignore_eos:true",
        ]

    streaming = aiperf_cfg.get("streaming", True)
    if streaming:
        gp_cmd.append("--streaming")

    # 서버가 응답 텍스트 재인코딩 대신 'usage.completion_tokens' 를 그대로 쓰게 한다.
    # 스트리밍이면 vllm 이 마지막 chunk 에 usage 를 실어주도록 stream_options 도 같이.
    if aiperf_cfg.get("use_server_token_count", False):
        gp_cmd.append("--use-server-token-count")
        if streaming:
            gp_cmd += [
                "--extra-inputs", "stream_options:{\"include_usage\":true}",
            ]

    for opt in aiperf_cfg.get("aiperf_extra") or []:
        gp_cmd.append(str(opt))

    full = docker_cmd + gp_cmd
    log("aiperf $ " + " ".join(shlex.quote(c) for c in full))
    subprocess.run(full, check=True, timeout=timeout)

    # genai-perf 결과 파싱: <artifact_dir>/profile_export_genai_perf.json
    summary_path = host_run_dir / "profile_export_genai_perf.json"
    if not summary_path.exists():
        cands = list(host_run_dir.rglob("*_genai_perf.json"))
        if not cands:
            raise FileNotFoundError(
                f"genai-perf summary not found under {host_run_dir}"
            )
        summary_path = cands[0]
    with open(summary_path) as f:
        summary = json.load(f)
    summary["__summary_path__"] = str(summary_path)
    return host_run_dir, summary


# ---------- Excel ----------

def ensure_workbook(xlsx_path: Path):
    if xlsx_path.exists():
        wb = load_workbook(xlsx_path)
        ws = wb.active
        existing = [c.value for c in ws[1]]
        if existing != COLUMNS:
            for idx, col in enumerate(COLUMNS, start=1):
                ws.cell(row=1, column=idx, value=col)
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "aiperf"
        ws.append(COLUMNS)
    return wb, ws


def append_row(xlsx_path: Path, row: dict) -> None:
    wb, ws = ensure_workbook(xlsx_path)
    ws.append([row.get(c) for c in COLUMNS])
    wb.save(xlsx_path)


def build_row(
    experiment_name: str,
    compile_cfg: dict,
    bench_cfg: dict,
    compiled_dir: Path,
    artifact_dir: Path | None,
    summary: dict | None,
    status: str,
    error: str | None,
) -> dict:
    row = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "experiment": experiment_name,
        "model_id": compile_cfg["model_id"],
        "rbln_batch_size": compile_cfg["rbln_batch_size"],
        "rbln_max_seq_len": compile_cfg["rbln_max_seq_len"],
        "rbln_tensor_parallel_size": compile_cfg["rbln_tensor_parallel_size"],
        "extra_compile_kwargs": json.dumps(
            compile_cfg.get("extra_compile_kwargs") or {}, sort_keys=True
        ),
        "random_input_len": bench_cfg.get("random_input_len"),
        "random_output_len": bench_cfg.get("random_output_len"),
        "num_prompts": bench_cfg.get("num_prompts"),
        "max_concurrency": bench_cfg.get("max_concurrency"),
        "compiled_dir": str(compiled_dir),
        "artifact_dir": str(artifact_dir) if artifact_dir else None,
        "status": status,
        "error": error,
    }
    if summary:
        row["summary_json"] = summary.get("__summary_path__")
        row.update(extract_aiperf_metrics(summary))
    return row


# ---------- Main ----------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_aiperf.yaml")
    ap.add_argument("--workdir", default=".")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(workdir)

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    xlsx_base = (workdir / cfg.get("result_xlsx", "aiperf_results.xlsx")).resolve()
    run_ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_path = xlsx_base.with_name(
        f"{xlsx_base.stem}_{run_ts}{xlsx_base.suffix}"
    )
    compile_root = (workdir / cfg.get("compile_root", "compiled_models")).resolve()
    artifact_root = (
        workdir / cfg.get("aiperf_artifact_dir", "aiperf_artifacts")
    ).resolve()
    serve_port = int(cfg.get("serve_port", 8000))
    serve_ready_timeout = int(cfg.get("serve_ready_timeout", 1800))
    bench_timeout = int(cfg.get("bench_timeout", 3600))
    log_dir = (workdir / "serve_logs").resolve()

    aiperf_cfg = cfg.get("aiperf") or {}
    if "image" not in aiperf_cfg:
        log("config.aiperf.image 가 필요합니다.")
        return 1
    if "served_model_name" not in aiperf_cfg:
        log("config.aiperf.served_model_name 이 필요합니다 (vllm serve --served-model-name 과 동일).")
        return 1
    if "tokenizer" not in aiperf_cfg:
        log("config.aiperf.tokenizer 가 필요합니다.")
        return 1

    # HF_TOKEN 시작 시 한 번 확인 (gated repo 대비)
    hf_env_name = aiperf_cfg.get("hf_token_env") or "HF_TOKEN"
    has_token = (
        aiperf_cfg.get("hf_token")
        or aiperf_cfg.get("hf_token_file")
        or os.environ.get(hf_env_name)
    )
    if not has_token:
        log(
            f"!! WARNING: HF token 이 없습니다 (env ${hf_env_name} / "
            "aiperf.hf_token / aiperf.hf_token_file 중 하나 필요). "
            "tokenizer 가 gated repo 면 bench 가 실패합니다."
        )

    experiments = cfg.get("experiments") or []
    if not experiments:
        log("config 에 experiments 가 비어있습니다.")
        return 1

    # vllm serve 에 붙일 추가 인자 (served-model-name 통일)
    serve_extra = [
        "--served-model-name", aiperf_cfg["served_model_name"],
    ]
    for opt in aiperf_cfg.get("vllm_serve_extra") or []:
        serve_extra.append(str(opt))

    # 매트릭스 전개 + compile 그룹핑
    grouped: dict[Path, dict] = {}
    total_runs = 0
    total_skipped = 0
    for exp in experiments:
        name, run_pairs, skipped = plan_experiment(exp)
        for c, b, why in skipped:
            log(f"[{name}] skip {b} (compile {c}) reason: {why}")
        total_skipped += len(skipped)
        for compile_cfg, bench_cfg in run_pairs:
            cdir = compile_dir_for(compile_cfg, compile_root)
            entry = grouped.setdefault(
                cdir,
                {"compile_cfg": compile_cfg, "items": []},
            )
            entry["items"].append((name, bench_cfg))
            total_runs += 1

    log(
        f"총 {len(grouped)}개 compile 그룹, "
        f"bench {total_runs}건 실행 예정 (skip {total_skipped}건), "
        f"결과: {xlsx_path}"
    )

    for i, (compiled_dir, group) in enumerate(grouped.items(), start=1):
        compile_cfg = group["compile_cfg"]
        items = group["items"]
        log(
            f"===== [{i}/{len(grouped)}] {compiled_dir.name} "
            f"(bench {len(items)}건) ====="
        )

        # 1) Compile (캐시)
        if is_compiled(compiled_dir):
            log(f"compile cache hit: {compiled_dir}")
        else:
            try:
                compile_model(compile_cfg, compiled_dir)
            except subprocess.CalledProcessError as e:
                err = f"compile failed: {e}"
                log(err)
                for exp_name, b in items:
                    append_row(
                        xlsx_path,
                        build_row(exp_name, compile_cfg, b, compiled_dir,
                                  None, None, "compile_error", err),
                    )
                continue

        # 2) Serve (served-model-name 지정)
        log_path = log_dir / f"serve_{compiled_dir.name}.log"
        proc = start_serve(
            compiled_dir, serve_port, log_path, extra_args=serve_extra
        )
        try:
            try:
                wait_for_serve(serve_port, proc, serve_ready_timeout)
            except Exception as e:
                err = f"serve failed: {e} (see {log_path})"
                log(err)
                for exp_name, b in items:
                    append_row(
                        xlsx_path,
                        build_row(exp_name, compile_cfg, b, compiled_dir,
                                  None, None, "serve_error", err),
                    )
                continue

            # vllm 이 실제로 등록한 모델 ID 를 가져와 genai-perf 에 그대로 넣는다.
            try:
                served_id = get_served_model_id(serve_port)
                log(f"  served model id = {served_id!r}")
            except Exception as e:
                err = f"could not fetch served model id: {e}"
                log(err)
                for exp_name, b in items:
                    append_row(
                        xlsx_path,
                        build_row(exp_name, compile_cfg, b, compiled_dir,
                                  None, None, "serve_error", err),
                    )
                continue

            # bench 케이스 사이 휴식 (vllm 이 다음 요청을 받기 직전 안정화)
            inter_bench_sleep = int(aiperf_cfg.get("inter_bench_sleep_s", 10))
            bench_retries = int(aiperf_cfg.get("bench_retries", 1))

            # 3) aiperf bench (한 서빙으로 여러 케이스 순차)
            for bi, (exp_name, b) in enumerate(items):
                if bi > 0 and inter_bench_sleep > 0:
                    log(f"  sleep {inter_bench_sleep}s before next bench")
                    time.sleep(inter_bench_sleep)

                # 매 bench 직전에 모델 ID 재확인 (서버 상태 변동 대비)
                try:
                    served_id = get_served_model_id(serve_port)
                except Exception as e:
                    err = f"server unresponsive before bench: {e}"
                    log(err)
                    append_row(
                        xlsx_path,
                        build_row(exp_name, compile_cfg, b, compiled_dir,
                                  None, None, "serve_error", err),
                    )
                    continue

                last_err: Exception | None = None
                ok = False
                for attempt in range(1, bench_retries + 2):  # 1회 + 재시도
                    try:
                        art_dir, summary = run_aiperf(
                            aiperf_cfg=aiperf_cfg,
                            bench_cfg=b,
                            artifact_root=artifact_root,
                            timeout=bench_timeout,
                            served_model_name=served_id,
                        )
                        append_row(
                            xlsx_path,
                            build_row(exp_name, compile_cfg, b, compiled_dir,
                                      art_dir, summary, "ok", None),
                        )
                        metrics = extract_aiperf_metrics(summary)
                        log(
                            f"aiperf ok -> req/s={metrics.get('request_throughput')} "
                            f"tok/s={metrics.get('output_token_throughput')} "
                            f"ttft_avg={metrics.get('ttft_avg')}"
                        )
                        ok = True
                        break
                    except (subprocess.CalledProcessError,
                            subprocess.TimeoutExpired,
                            FileNotFoundError) as e:
                        last_err = e
                        log(f"aiperf attempt {attempt} failed: {e}")
                        if attempt <= bench_retries:
                            time.sleep(inter_bench_sleep)
                if not ok:
                    err = f"aiperf failed after {bench_retries + 1} attempts: {last_err}"
                    append_row(
                        xlsx_path,
                        build_row(exp_name, compile_cfg, b, compiled_dir,
                                  None, None, "bench_error", err),
                    )
        finally:
            # 4) Kill serve
            stop_serve(proc)

    log("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
