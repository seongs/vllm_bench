#!/usr/bin/env python3
"""Compile -> vllm serve -> vllm bench serve -> kill 사이클 자동화.

사용: python3 run_benchmark.py --config config.yaml
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests
import yaml
from openpyxl import Workbook, load_workbook


# 엑셀 컬럼 순서 (한 번 정해 두면 row append 만 함)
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
    "duration_s",
    "completed",
    "total_input_tokens",
    "total_output_tokens",
    "request_throughput",
    "output_throughput",
    "total_token_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_itl_ms",
    "median_itl_ms",
    "p99_itl_ms",
    "mean_tpot_ms",
    "median_tpot_ms",
    "p99_tpot_ms",
    "mean_e2el_ms",
    "median_e2el_ms",
    "p99_e2el_ms",
    "compiled_dir",
    "bench_json",
    "status",
    "error",
]


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------- Compile ----------

def compile_dir_for(compile_cfg: dict, compile_root: Path) -> Path:
    """동일 조합이면 같은 디렉터리 경로를 돌려준다 (캐시 키)."""
    model_basename = os.path.basename(compile_cfg["model_id"])
    extra = compile_cfg.get("extra_compile_kwargs") or {}
    # extra kwargs 도 캐시 키에 포함 (해시)
    extra_hash = hashlib.md5(
        json.dumps(extra, sort_keys=True).encode()
    ).hexdigest()[:6]
    name = (
        f"{model_basename}"
        f"_b{compile_cfg['rbln_batch_size']}"
        f"_s{compile_cfg['rbln_max_seq_len']}"
        f"_tp{compile_cfg['rbln_tensor_parallel_size']}"
        f"_{extra_hash}"
    )
    return compile_root / name


def is_compiled(path: Path) -> bool:
    return (path / "rbln_config.json").exists()


def compile_model(compile_cfg: dict, out_dir: Path) -> None:
    """서브프로세스로 컴파일 (메모리/디바이스 자원 격리 위해)."""
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    extra = compile_cfg.get("extra_compile_kwargs") or {}
    extra_lines = "".join(
        f"    {k}={v!r},\n" for k, v in extra.items()
    )

    code = (
        "import os\n"
        "from optimum.rbln import RBLNAutoModelForCausalLM\n"
        "model = RBLNAutoModelForCausalLM.from_pretrained(\n"
        f"    model_id={compile_cfg['model_id']!r},\n"
        "    export=True,\n"
        f"    rbln_batch_size={compile_cfg['rbln_batch_size']},\n"
        f"    rbln_max_seq_len={compile_cfg['rbln_max_seq_len']},\n"
        f"    rbln_tensor_parallel_size={compile_cfg['rbln_tensor_parallel_size']},\n"
        f"{extra_lines}"
        ")\n"
        f"model.save_pretrained({str(out_dir)!r})\n"
    )

    log(f"compile -> {out_dir}")
    subprocess.run(["python3", "-c", code], check=True)


# ---------- Serve ----------

def start_serve(
    compiled_dir: Path,
    port: int,
    log_path: Path,
    extra_args: list[str] | None = None,
) -> subprocess.Popen:
    cmd = [
        "vllm", "serve", str(compiled_dir),
        "--port", str(port),
    ]
    if extra_args:
        cmd += list(extra_args)
    log(f"serve  $ {' '.join(shlex.quote(c) for c in cmd)}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    f = open(log_path, "w")
    return subprocess.Popen(
        cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,  # 프로세스 그룹 통째로 종료 가능하게
    )


def wait_for_serve(port: int, proc: subprocess.Popen, timeout: int) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"vllm serve process exited early (code={proc.returncode}), check log"
            )
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                log(f"serve ready ({port})")
                return
        except requests.RequestException:
            pass
        time.sleep(3)
    raise TimeoutError(f"vllm serve not ready within {timeout}s")


def stop_serve(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    log("serve stopping...")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        log("serve SIGKILL")
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait(timeout=30)
    except ProcessLookupError:
        pass
    # NPU 자원이 풀릴 시간 약간
    time.sleep(5)


# ---------- Bench ----------

def run_bench(
    served_model_path: str,
    port: int,
    bench_cfg: dict,
    result_dir: Path,
    timeout: int,
) -> dict:
    result_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = (
        f"bench_{ts}_in{bench_cfg['random_input_len']}"
        f"_out{bench_cfg['random_output_len']}"
        f"_n{bench_cfg['num_prompts']}"
        f"_c{bench_cfg['max_concurrency']}.json"
    )

    cmd = [
        "vllm", "bench", "serve",
        "--backend", "vllm",
        "--model", served_model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--dataset-name", "random",
        "--random-input-len", str(bench_cfg["random_input_len"]),
        "--random-output-len", str(bench_cfg["random_output_len"]),
        "--num-prompts", str(bench_cfg["num_prompts"]),
        "--max-concurrency", str(bench_cfg["max_concurrency"]),
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--save-result",
        "--result-dir", str(result_dir),
        "--result-filename", filename,
    ]
    log(f"bench  $ {' '.join(shlex.quote(c) for c in cmd)}")
    subprocess.run(cmd, check=True, timeout=timeout)

    result_path = result_dir / filename
    with open(result_path) as f:
        data = json.load(f)
    data["__result_path__"] = str(result_path)
    return data


# ---------- Excel ----------

def ensure_workbook(xlsx_path: Path):
    if xlsx_path.exists():
        wb = load_workbook(xlsx_path)
        ws = wb.active
        existing = [c.value for c in ws[1]]
        if existing != COLUMNS:
            # 새 컬럼 추가 시: 일단 헤더 갱신 (기존 row 는 그대로 둠)
            for idx, col in enumerate(COLUMNS, start=1):
                ws.cell(row=1, column=idx, value=col)
    else:
        wb = Workbook()
        ws = wb.active
        ws.title = "results"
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
    bench_result: dict | None,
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
        "status": status,
        "error": error,
    }
    if bench_result:
        row["bench_json"] = bench_result.get("__result_path__")
        for key in (
            "duration",
            "completed",
            "total_input_tokens",
            "total_output_tokens",
            "request_throughput",
            "output_throughput",
            "total_token_throughput",
            "mean_ttft_ms",
            "median_ttft_ms",
            "p99_ttft_ms",
            "mean_itl_ms",
            "median_itl_ms",
            "p99_itl_ms",
            "mean_tpot_ms",
            "median_tpot_ms",
            "p99_tpot_ms",
            "mean_e2el_ms",
            "median_e2el_ms",
            "p99_e2el_ms",
        ):
            out_key = "duration_s" if key == "duration" else key
            row[out_key] = bench_result.get(key)
    return row


# ---------- Sweep expansion ----------

# extra_compile_kwargs 는 dict 통째로 한 값. 그 외 필드는 list 면 sweep 축.
_NON_SWEEP_KEYS = {"extra_compile_kwargs"}


def expand_grid(spec: dict) -> list[dict]:
    """필드 중 list 인 것들을 cartesian 으로 펼친다.

    extra_compile_kwargs 처럼 dict 인 필드는 그대로(통째로) 한 값으로 다룬다.
    단 그 필드가 list-of-dict 이면 그 list 자체가 축이 된다.
    """
    keys: list[str] = []
    axes: list[list[Any]] = []
    for k, v in spec.items():
        if k in _NON_SWEEP_KEYS:
            # dict 면 통째 한 값, list 면 그대로 축으로
            axes.append(v if isinstance(v, list) else [v])
        elif isinstance(v, list):
            axes.append(v)
        else:
            axes.append([v])
        keys.append(k)
    return [dict(zip(keys, combo)) for combo in itertools.product(*axes)]


def expand_bench(bench_spec: Any) -> list[dict]:
    """bench: dict (sweep) 또는 list (각 항목이 dict 이고 그 안에서 또 sweep 가능)."""
    if bench_spec is None:
        return []
    if isinstance(bench_spec, dict):
        return expand_grid(bench_spec)
    out: list[dict] = []
    for item in bench_spec:
        out.extend(expand_grid(item))
    return out


def eval_skip(exprs: list[str] | None, env: dict) -> str | None:
    """skip_when 의 식 중 하나라도 True 면 해당 식을 돌려준다."""
    if not exprs:
        return None
    safe_env = {"__builtins__": {}}
    for e in exprs:
        try:
            if bool(eval(e, safe_env, env)):
                return e
        except Exception as ex:
            log(f"skip_when '{e}' 평가 실패 ({ex}) -> 해당 조건은 무시")
    return None


def plan_experiment(exp: dict) -> tuple[str, list[tuple[dict, dict]], list[tuple[dict, dict, str]]]:
    """experiment 한 개를 펼쳐서 (이름, 실행할 (compile,bench) 페어, 스킵된 것들) 반환.

    같은 compile 키는 자연히 compile_dir_for 에서 dedup 되므로 여기서는 단순 cartesian.
    """
    name = exp.get("name") or "exp"
    compile_combos = expand_grid(exp["compile"])
    bench_combos = expand_bench(exp.get("bench"))
    skip_exprs = exp.get("skip_when") or []

    run_pairs: list[tuple[dict, dict]] = []
    skipped: list[tuple[dict, dict, str]] = []
    for c in compile_combos:
        for b in bench_combos:
            env = {**c, **b}
            hit = eval_skip(skip_exprs, env)
            if hit:
                skipped.append((c, b, hit))
            else:
                run_pairs.append((c, b))
    return name, run_pairs, skipped


# ---------- Main ----------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--workdir", default=".", help="결과/컴파일 경로의 기준 디렉터리")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    os.chdir(workdir)

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    # 실행할 때마다 새 엑셀 파일 (타임스탬프 접미사). config 값은 base 이름.
    xlsx_base = (workdir / cfg.get("result_xlsx", "results.xlsx")).resolve()
    run_ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_path = xlsx_base.with_name(
        f"{xlsx_base.stem}_{run_ts}{xlsx_base.suffix}"
    )
    compile_root = (workdir / cfg.get("compile_root", "compiled_models")).resolve()
    bench_result_dir = (
        workdir / cfg.get("bench_result_dir", "bench_raw")
    ).resolve()
    serve_port = int(cfg.get("serve_port", 8000))
    serve_ready_timeout = int(cfg.get("serve_ready_timeout", 1800))
    bench_timeout = int(cfg.get("bench_timeout", 3600))
    log_dir = (workdir / "serve_logs").resolve()

    experiments = cfg.get("experiments") or []
    if not experiments:
        log("config 에 experiments 가 비어있습니다.")
        return 1

    # 1) 모든 experiment 를 펼쳐서 (name, compile_cfg, bench_cfg) 리스트로 만든 뒤
    #    같은 compile_dir 끼리 묶어 한 번만 컴파일/서빙하도록 그룹핑.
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
            entry = grouped.setdefault(cdir, {
                "compile_cfg": compile_cfg,
                "items": [],  # list of (exp_name, bench_cfg)
            })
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
                        build_row(exp_name, compile_cfg, b, compiled_dir, None, "compile_error", err),
                    )
                continue

        # 2) Serve
        log_path = log_dir / f"serve_{compiled_dir.name}.log"
        proc = start_serve(compiled_dir, serve_port, log_path)
        try:
            try:
                wait_for_serve(serve_port, proc, serve_ready_timeout)
            except Exception as e:
                err = f"serve failed: {e} (see {log_path})"
                log(err)
                for exp_name, b in items:
                    append_row(
                        xlsx_path,
                        build_row(exp_name, compile_cfg, b, compiled_dir, None, "serve_error", err),
                    )
                continue

            # 3) Bench (한 서빙 인스턴스로 여러 bench 케이스 순차 실행)
            for exp_name, b in items:
                try:
                    result = run_bench(
                        served_model_path=str(compiled_dir),
                        port=serve_port,
                        bench_cfg=b,
                        result_dir=bench_result_dir,
                        timeout=bench_timeout,
                    )
                    append_row(
                        xlsx_path,
                        build_row(exp_name, compile_cfg, b, compiled_dir, result, "ok", None),
                    )
                    log(f"bench ok -> {result.get('request_throughput')} req/s, "
                        f"{result.get('output_throughput')} tok/s")
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                    err = f"bench failed: {e}"
                    log(err)
                    append_row(
                        xlsx_path,
                        build_row(exp_name, compile_cfg, b, compiled_dir, None, "bench_error", err),
                    )
        finally:
            # 4) Kill serve
            stop_serve(proc)

    log("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
