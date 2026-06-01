#!/usr/bin/env python3
"""results_*.xlsx / aiperf_results_*.xlsx 로부터 metric 별 그래프를 만들어
한 슬라이드당 한 metric 으로 .pptx 파일을 만든다.

사용:
  python3 make_pptx.py --xlsx aiperf_results_20260518_153609.xlsx
  python3 make_pptx.py --xlsx results_x.xlsx --output report.pptx --title "Run A"
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt


# (column_name, "Y 축 라벨", lower-is-better?). column 이 없으면 자동으로 스킵.
METRICS: list[tuple[str, str, bool]] = [
    ("request_throughput",      "Request Throughput (req/s)",       False),
    ("output_token_throughput", "Output Token Throughput (tok/s)",  False),
    ("ttft_avg",                "TTFT avg (ms)",                    True),
    ("ttft_p99",                "TTFT p99 (ms)",                    True),
    ("itl_avg",                 "Inter-Token Latency avg (ms)",     True),
    ("itl_p99",                 "Inter-Token Latency p99 (ms)",     True),
    ("request_latency_avg",     "Request Latency avg (ms)",         True),
    ("request_latency_p99",     "Request Latency p99 (ms)",         True),
    # vllm bench 쪽 결과면 위 키 일부 대신 아래 키 사용
    ("mean_ttft_ms",            "TTFT mean (ms)",                   True),
    ("p99_ttft_ms",             "TTFT p99 (ms)",                    True),
    ("mean_itl_ms",             "ITL mean (ms)",                    True),
    ("p99_itl_ms",              "ITL p99 (ms)",                     True),
]


def load(xlsx: Path) -> pd.DataFrame:
    df = pd.read_excel(xlsx)
    if "status" in df.columns:
        df = df[df["status"] == "ok"]
    if df.empty:
        raise SystemExit(f"no ok rows in {xlsx}")
    return df


def group_label(row) -> str:
    parts = []
    if "rbln_batch_size" in row and pd.notna(row["rbln_batch_size"]):
        parts.append(f"b{int(row['rbln_batch_size'])}")
    if "rbln_tensor_parallel_size" in row and pd.notna(row["rbln_tensor_parallel_size"]):
        parts.append(f"tp{int(row['rbln_tensor_parallel_size'])}")
    if "rbln_max_seq_len" in row and pd.notna(row["rbln_max_seq_len"]):
        parts.append(f"s{int(row['rbln_max_seq_len'])}")
    return "_".join(parts) or "model"


def io_label(row) -> str:
    return f"in{int(row['random_input_len'])}/out{int(row['random_output_len'])}"


def plot_metric(df: pd.DataFrame, metric: str, ylabel: str, lower_better: bool,
                out_path: Path) -> bool:
    """metric 컬럼 하나에 대해 그래프 1장 생성. 그릴 데이터 없으면 False."""
    if metric not in df.columns:
        return False
    sub = df.dropna(subset=[metric, "max_concurrency"]).copy()
    if sub.empty:
        return False

    sub["__group__"] = sub.apply(group_label, axis=1)
    sub["__io__"] = sub.apply(io_label, axis=1)

    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    groups = sorted(sub["__group__"].unique())
    ios = sorted(sub["__io__"].unique())
    cmap = plt.get_cmap("tab10")
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    for gi, g in enumerate(groups):
        for ii, io in enumerate(ios):
            line = sub[(sub["__group__"] == g) & (sub["__io__"] == io)]
            if line.empty:
                continue
            line = line.sort_values("max_concurrency")
            ax.plot(
                line["max_concurrency"], line[metric],
                color=cmap(gi % 10),
                marker=markers[ii % len(markers)],
                linestyle="-",
                linewidth=1.5,
                label=f"{g} | {io}",
            )

    ax.set_xlabel("max_concurrency")
    ax.set_ylabel(ylabel)
    title = ylabel + ("  (↓ lower is better)" if lower_better else "  (↑ higher is better)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if sub["max_concurrency"].nunique() > 1:
        ax.set_xscale("log", base=2)
    ax.legend(loc="best", fontsize=8, framealpha=0.85)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return True


def build_pptx(images: list[tuple[str, Path]], title: str, out_pptx: Path,
               xlsx_name: str) -> None:
    prs = Presentation()
    # 16:9
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 표지
    blank = prs.slide_layouts[6]
    s = prs.slides.add_slide(blank)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(12), Inches(2))
    tf = tb.text_frame
    tf.text = title
    tf.paragraphs[0].runs[0].font.size = Pt(40)
    sub = s.shapes.add_textbox(Inches(0.5), Inches(4.0), Inches(12), Inches(1))
    sub.text_frame.text = f"source: {xlsx_name}"
    sub.text_frame.paragraphs[0].runs[0].font.size = Pt(16)

    # metric 별 슬라이드
    for caption, img_path in images:
        s = prs.slides.add_slide(blank)
        # 제목
        tb = s.shapes.add_textbox(Inches(0.4), Inches(0.2), Inches(12.5), Inches(0.7))
        tb.text_frame.text = caption
        tb.text_frame.paragraphs[0].runs[0].font.size = Pt(22)
        # 그림
        s.shapes.add_picture(
            str(img_path),
            Inches(0.5), Inches(1.0),
            width=Inches(12.3),
        )

    prs.save(out_pptx)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True, help="결과 xlsx 경로")
    ap.add_argument("--output", default=None, help="출력 .pptx (기본: <xlsx>.pptx)")
    ap.add_argument("--title", default=None, help="표지 제목")
    args = ap.parse_args()

    xlsx = Path(args.xlsx).resolve()
    if not xlsx.exists():
        print(f"not found: {xlsx}", file=sys.stderr)
        return 1
    out = Path(args.output).resolve() if args.output else xlsx.with_suffix(".pptx")
    title = args.title or xlsx.stem

    df = load(xlsx)
    print(f"loaded {len(df)} ok rows")

    images: list[tuple[str, Path]] = []
    with tempfile.TemporaryDirectory() as td:
        for metric, ylabel, lb in METRICS:
            img = Path(td) / f"{metric}.png"
            if plot_metric(df, metric, ylabel, lb, img):
                # PPT 빌드까지 살아있어야 하므로 임시 dir 안에서 한 번에 처리
                images.append((ylabel, img))
                print(f"  plotted {metric}")

        if not images:
            print("아무 metric 도 그릴 수 없습니다 (컬럼 부재).", file=sys.stderr)
            return 1

        build_pptx(images, title, out, xlsx.name)

    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
