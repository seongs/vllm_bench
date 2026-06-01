"""Streamlit UI for vllm_bench.

Run:
    streamlit run app.py

탭 구성:
  - Config   : config.yaml 편집 + sweep 매트릭스 프리뷰 (skip_when 포함)
  - Run      : run_benchmark.py 를 subprocess 로 실행, 실시간 로그 스트림
  - Results  : 누적된 results_*.xlsx 들을 불러와 정렬/필터/그래프
"""
from __future__ import annotations

import datetime as dt
import subprocess
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

from run_vllm_bench import expand_grid, plan_experiment

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.yaml"

st.set_page_config(page_title="vllm_bench", layout="wide")


def _flatten_row(name, compile_cfg, bench_cfg, skipped=False, reason="") -> dict:
    row = {"experiment": name, "skipped": skipped, "skip_reason": reason}
    for k, v in compile_cfg.items():
        row[f"c.{k}"] = v if not isinstance(v, dict) else str(v)
    for k, v in bench_cfg.items():
        row[f"b.{k}"] = v
    return row


tab_cfg, tab_run, tab_res = st.tabs(["⚙ Config", "▶ Run", "📊 Results"])


# ============================================================
# Config tab
# ============================================================
with tab_cfg:
    st.subheader("config.yaml")
    cfg_path_str = st.text_input(
        "Config 경로", value=str(DEFAULT_CONFIG)
    )
    cfg_path = Path(cfg_path_str)

    initial = cfg_path.read_text() if cfg_path.exists() else ""
    text = st.text_area(
        "YAML", value=initial, height=500, key="cfg_yaml"
    )

    col_a, col_b, col_c = st.columns([1, 1, 4])
    if col_a.button("💾 Save", use_container_width=True):
        try:
            yaml.safe_load(text)  # 검증
            cfg_path.write_text(text)
            st.success(f"Saved: {cfg_path}")
        except yaml.YAMLError as e:
            st.error(f"YAML error: {e}")

    if col_b.button("🔍 Preview", use_container_width=True):
        try:
            cfg = yaml.safe_load(text) or {}
            rows = []
            for exp in cfg.get("experiments") or []:
                name, runs, skipped = plan_experiment(exp)
                for c, b in runs:
                    rows.append(_flatten_row(name, c, b, skipped=False))
                for c, b, why in skipped:
                    rows.append(_flatten_row(name, c, b, skipped=True, reason=why))
            if not rows:
                st.info("실행할 조합이 없습니다.")
            else:
                df = pd.DataFrame(rows)
                run_n = int((~df["skipped"]).sum())
                skip_n = int(df["skipped"].sum())
                st.write(f"**Will run: {run_n}**, skipped: {skip_n}")
                st.dataframe(df, use_container_width=True)
        except Exception as e:
            st.error(str(e))


# ============================================================
# Run tab
# ============================================================
with tab_run:
    st.subheader("Run benchmark")

    if "proc" not in st.session_state:
        st.session_state.proc = None
        st.session_state.log_path = None

    proc = st.session_state.proc
    running = proc is not None and proc.poll() is None

    col1, col2, col3 = st.columns([1, 1, 4])

    if col1.button("▶ Start", disabled=running, use_container_width=True):
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = ROOT / "app_logs"
        log_dir.mkdir(exist_ok=True)
        log_path = log_dir / f"run_{ts}.log"
        f = open(log_path, "w", buffering=1)  # line-buffered
        p = subprocess.Popen(
            ["python3", "-u", str(ROOT / "run_vllm_bench.py"),
             "--config", cfg_path_str],
            stdout=f,
            stderr=subprocess.STDOUT,
            cwd=str(ROOT),
        )
        st.session_state.proc = p
        st.session_state.log_path = log_path
        st.rerun()

    if col2.button("■ Stop", disabled=not running, use_container_width=True):
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        st.rerun()

    status_box = st.empty()
    log_box = st.empty()

    if proc is None:
        status_box.info("아직 실행 안 됨. Start 를 누르세요.")
    else:
        log_path = st.session_state.log_path
        if running:
            status_box.warning(
                f"⏳ Running… pid={proc.pid}, log={log_path}"
            )
        else:
            code = proc.returncode
            kind = "✅ Done" if code == 0 else f"❌ Failed (code={code})"
            status_box.success(kind) if code == 0 else status_box.error(kind)

        if log_path and log_path.exists():
            log_text = log_path.read_text()
            # 너무 길면 뒤만
            log_box.code(log_text[-30000:], language="log")

        if running:
            time.sleep(2)
            st.rerun()


# ============================================================
# Results tab
# ============================================================
with tab_res:
    st.subheader("Results")

    workdir = st.text_input(
        "결과 디렉터리", value=str(ROOT), key="res_dir"
    )
    wd = Path(workdir)
    xlsx_files = sorted(wd.glob("results*.xlsx"))

    if not xlsx_files:
        st.info(f"{wd} 안에 results*.xlsx 가 없습니다.")
    else:
        names = [f.name for f in xlsx_files]
        chosen = st.multiselect(
            "Result files",
            names,
            default=[names[-1]],
        )
        dfs = []
        for name in chosen:
            try:
                d = pd.read_excel(wd / name)
                d["__source__"] = name
                dfs.append(d)
            except Exception as e:
                st.warning(f"{name}: {e}")
        if dfs:
            df = pd.concat(dfs, ignore_index=True)

            # ----- filters -----
            with st.expander("Filters", expanded=True):
                fcols = st.columns(4)
                if "status" in df.columns:
                    statuses = sorted(df["status"].dropna().unique().tolist())
                    chosen_st = fcols[0].multiselect(
                        "status", statuses, default=statuses
                    )
                    df = df[df["status"].isin(chosen_st)]
                if "model_id" in df.columns:
                    models = sorted(df["model_id"].dropna().unique().tolist())
                    chosen_m = fcols[1].multiselect(
                        "model_id", models, default=models
                    )
                    df = df[df["model_id"].isin(chosen_m)]
                if "rbln_tensor_parallel_size" in df.columns:
                    tps = sorted(
                        df["rbln_tensor_parallel_size"].dropna().unique().tolist()
                    )
                    chosen_tp = fcols[2].multiselect("tp", tps, default=tps)
                    df = df[df["rbln_tensor_parallel_size"].isin(chosen_tp)]
                if "rbln_batch_size" in df.columns:
                    bs = sorted(
                        df["rbln_batch_size"].dropna().unique().tolist()
                    )
                    chosen_bs = fcols[3].multiselect("batch", bs, default=bs)
                    df = df[df["rbln_batch_size"].isin(chosen_bs)]

            st.write(f"{len(df)} rows")
            st.dataframe(df, use_container_width=True, hide_index=True)

            # ----- chart -----
            st.markdown("---")
            st.subheader("Chart")
            num_cols = df.select_dtypes(include="number").columns.tolist()
            all_cols = df.columns.tolist()

            ccols = st.columns(4)
            x_default = "max_concurrency" if "max_concurrency" in all_cols else all_cols[0]
            y_default = (
                "output_throughput" if "output_throughput" in num_cols
                else (num_cols[0] if num_cols else None)
            )

            x = ccols[0].selectbox(
                "X", all_cols,
                index=all_cols.index(x_default),
            )
            y = ccols[1].selectbox(
                "Y", num_cols,
                index=num_cols.index(y_default) if y_default in num_cols else 0,
            )
            color_opts = ["(none)"] + all_cols
            color = ccols[2].selectbox("Color", color_opts, index=0)
            chart_kind = ccols[3].selectbox("Chart", ["line", "scatter", "bar"], index=0)

            if y and len(df):
                plot_df = df.sort_values(x) if x in df.columns else df
                color_col = None if color == "(none)" else color
                kwargs = dict(x=x, y=y, color=color_col)
                if chart_kind == "line":
                    fig = px.line(plot_df, markers=True, **kwargs)
                elif chart_kind == "scatter":
                    fig = px.scatter(plot_df, **kwargs)
                else:
                    fig = px.bar(plot_df, barmode="group", **kwargs)
                st.plotly_chart(fig, use_container_width=True)
