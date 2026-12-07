#!/usr/bin/env python3
"""
Step 9: Evaluation & visualization.

Evaluates engine predictions (v1 rules, v2 ML LOOCV) against -O2, -O3, and random search (best.csv).
Reports speedup, binary size, compile time, correctness, and wins/ties/losses.
Generates summary CSV (results/eval_summary.csv) and 3 bar charts in results/.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench  # noqa: E402
import engine as engine_mod  # noqa: E402
import search as search_mod  # noqa: E402

EVAL_CSV = bench.RESULTS_DIR / "eval_summary.csv"
TIE_TOL = 0.01  # +/- 1% runtime counts as a tie


def classify_wtl(candidate_rt: float, ref_rt: float, tol: float = TIE_TOL) -> str:
    """Classify candidate vs reference runtime as win, tie, or loss."""
    if not np.isfinite(candidate_rt) or not np.isfinite(ref_rt) or ref_rt <= 0:
        return "loss"
    ratio = candidate_rt / ref_rt
    if ratio < (1.0 - tol):
        return "win"
    if ratio > (1.0 + tol):
        return "loss"
    return "tie"


def load_baseline_table(runs_csv: Path) -> pd.DataFrame:
    """Load latest baseline rows (-O2, -O3, -Os) from results/runs.csv."""
    if not runs_csv.exists():
        return pd.DataFrame()
    df = pd.read_csv(runs_csv)
    df = df[df["correct"].astype(str).str.lower() == "true"].copy()
    # Keep most recent entry per (program, passes)
    df = df.drop_duplicates(subset=["program", "passes"], keep="last")
    return df


def evaluate_predictions(
    runs: int = 10,
    timeout: float = 30.0,
    cpu_core: int = 2,
    skip_exec: bool = False,
) -> pd.DataFrame:
    """Evaluate v1 and v2 engine sequences and combine with baselines + random search."""
    preds_df = pd.read_csv(engine_mod.PREDICTIONS_CSV)
    runs_df = load_baseline_table(bench.RUNS_CSV)
    best_df = pd.read_csv(search_mod.BEST_CSV) if search_mod.BEST_CSV.exists() else pd.DataFrame()

    clang_path = opt_path = ""
    if not skip_exec:
        clang_path, opt_path = bench.check_toolchain()

    rows: List[Dict[str, object]] = []
    for rec in preds_df.to_dict(orient="records"):
        prog = str(rec["program"])
        src_path = bench.BENCH_DIR / f"{prog}.c"

        def lookup_run(passes_label: str) -> Dict[str, object]:
            sub = runs_df[(runs_df["program"] == prog) & (runs_df["passes"] == passes_label)]
            if len(sub) > 0:
                r = sub.iloc[-1]
                return {
                    "runtime": float(r["runtime"]),
                    "size": int(r["size"]),
                    "compile_time": float(r["compile_time"]),
                    "correct": True,
                }
            return {"runtime": np.nan, "size": np.nan, "compile_time": np.nan, "correct": False}

        o2 = lookup_run("-O2")
        o3 = lookup_run("-O3")

        if len(best_df) > 0 and prog in set(best_df["program"]):
            b = best_df[best_df["program"] == prog].iloc[-1]
            rand_rt = float(b["best_runtime"])
            rand_sz = int(b["best_size"])
            rand_ct = np.nan
            rand_ok = True
        else:
            rand_rt = rand_sz = rand_ct = np.nan
            rand_ok = False

        v1_passes = str(rec.get("v1_passes", "") or "")
        v2_passes = str(rec.get("v2_passes", "") or "")

        def run_or_lookup(passes_str: str) -> Dict[str, object]:
            if not passes_str or passes_str == "nan":
                return {"runtime": np.nan, "size": np.nan, "compile_time": np.nan, "correct": False}
            existing = lookup_run(passes_str)
            if skip_exec or existing["correct"]:
                return existing
            if not src_path.exists():
                return existing
            try:
                ref_chk, _, _, _ = bench.get_o0_reference(
                    src_path, clang_path=clang_path, timeout=timeout, cpu_core=cpu_core
                )
                res = bench.benchmark_config(
                    src_path,
                    passes_str,
                    ref_chk,
                    runs=runs,
                    timeout=timeout,
                    cpu_core=cpu_core,
                    clang_path=clang_path,
                    opt_path=opt_path,
                )
                bench.append_run_row(res)
                return res
            except (subprocess.SubprocessError, OSError) as exc:
                print(f"  [warn] {prog} failed with passes={passes_str}: {exc}", file=sys.stderr)
                return {"runtime": np.nan, "size": np.nan, "compile_time": np.nan, "correct": False}

        v1_res = run_or_lookup(v1_passes)
        v2_res = run_or_lookup(v2_passes)

        o2_rt = float(o2["runtime"])
        o3_rt = float(o3["runtime"])
        v1_rt = float(v1_res["runtime"])
        v2_rt = float(v2_res["runtime"])

        rows.append(
            {
                "program": prog,
                "o2_runtime": o2_rt,
                "o3_runtime": o3_rt,
                "search_runtime": rand_rt,
                "v1_runtime": v1_rt,
                "v2_runtime": v2_rt,
                "o2_size": o2["size"],
                "o3_size": o3["size"],
                "search_size": rand_sz,
                "v1_size": v1_res["size"],
                "v2_size": v2_res["size"],
                "o2_compile_time": o2["compile_time"],
                "o3_compile_time": o3["compile_time"],
                "v1_compile_time": v1_res["compile_time"],
                "v2_compile_time": v2_res["compile_time"],
                "v1_correct": bool(v1_res["correct"]),
                "v2_correct": bool(v2_res["correct"]),
                "v1_speedup_vs_o2": round(o2_rt / v1_rt, 4) if np.isfinite(o2_rt) and np.isfinite(v1_rt) and v1_rt > 0 else np.nan,
                "v2_speedup_vs_o2": round(o2_rt / v2_rt, 4) if np.isfinite(o2_rt) and np.isfinite(v2_rt) and v2_rt > 0 else np.nan,
                "v1_speedup_vs_o3": round(o3_rt / v1_rt, 4) if np.isfinite(o3_rt) and np.isfinite(v1_rt) and v1_rt > 0 else np.nan,
                "v2_speedup_vs_o3": round(o3_rt / v2_rt, 4) if np.isfinite(o3_rt) and np.isfinite(v2_rt) and v2_rt > 0 else np.nan,
                "search_speedup_vs_o2": round(o2_rt / rand_rt, 4) if np.isfinite(o2_rt) and np.isfinite(rand_rt) and rand_rt > 0 else np.nan,
                "v1_vs_o2": classify_wtl(v1_rt, o2_rt),
                "v2_vs_o2": classify_wtl(v2_rt, o2_rt),
                "v2_vs_o3": classify_wtl(v2_rt, o3_rt),
                "search_vs_o3": classify_wtl(rand_rt, o3_rt),
            }
        )

    out_df = pd.DataFrame(rows)
    EVAL_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(EVAL_CSV, index=False)
    return out_df


def plot_charts(df: pd.DataFrame, out_dir: Path = bench.RESULTS_DIR) -> List[Path]:
    """Generate 3 grouped bar charts: Speedup vs -O2, Binary Size, Compile Time."""
    out_dir.mkdir(parents=True, exist_ok=True)
    programs = df["program"].tolist()
    x = np.arange(len(programs))
    width = 0.22
    generated: List[Path] = []

    # 1. Speedup vs -O2 (higher is better)
    fig, ax = plt.subplots(figsize=(12, 5))
    o3_sp = (df["o2_runtime"] / df["o3_runtime"]).fillna(0)
    v1_sp = df["v1_speedup_vs_o2"].fillna(0)
    v2_sp = df["v2_speedup_vs_o2"].fillna(0)
    sr_sp = df["search_speedup_vs_o2"].fillna(0)

    ax.bar(x - 1.5 * width, o3_sp, width, label="-O3")
    ax.bar(x - 0.5 * width, v1_sp, width, label="Engine v1 (Rules)")
    ax.bar(x + 0.5 * width, v2_sp, width, label="Engine v2 (ML LOOCV)")
    ax.bar(x + 1.5 * width, sr_sp, width, label="Random+Greedy Search")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="-O2 baseline (1.0x)")
    ax.set_xticks(x)
    ax.set_xticklabels(programs, rotation=35, ha="right")
    ax.set_ylabel("Speedup vs -O2 (higher is better)")
    ax.set_title("Runtime Speedup Relative to -O2")
    ax.legend()
    fig.tight_layout()
    p1 = out_dir / "chart_speedup.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(p1)

    # 2. Binary size (bytes)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 1.5 * width, df["o2_size"].fillna(0), width, label="-O2")
    ax.bar(x - 0.5 * width, df["o3_size"].fillna(0), width, label="-O3")
    ax.bar(x + 0.5 * width, df["v1_size"].fillna(0), width, label="Engine v1")
    ax.bar(x + 1.5 * width, df["v2_size"].fillna(0), width, label="Engine v2")
    ax.set_xticks(x)
    ax.set_xticklabels(programs, rotation=35, ha="right")
    ax.set_ylabel("Executable Size (bytes)")
    ax.set_title("Compiled Binary Size Comparison")
    ax.legend()
    fig.tight_layout()
    p2 = out_dir / "chart_size.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(p2)

    # 3. Compile time (seconds)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 1.5 * width, df["o2_compile_time"].fillna(0), width, label="-O2")
    ax.bar(x - 0.5 * width, df["o3_compile_time"].fillna(0), width, label="-O3")
    ax.bar(x + 0.5 * width, df["v1_compile_time"].fillna(0), width, label="Engine v1")
    ax.bar(x + 1.5 * width, df["v2_compile_time"].fillna(0), width, label="Engine v2")
    ax.set_xticks(x)
    ax.set_xticklabels(programs, rotation=35, ha="right")
    ax.set_ylabel("Compile Time (s)")
    ax.set_title("Compile Time Comparison")
    ax.legend()
    fig.tight_layout()
    p3 = out_dir / "chart_compile_time.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(p3)

    return generated


def print_wtl_summary(df: pd.DataFrame) -> None:
    """Print wins/ties/losses counts across evaluated columns."""
    for col in ["v1_vs_o2", "v2_vs_o2", "v2_vs_o3", "search_vs_o3"]:
        if col in df.columns:
            vc = df[col].value_counts().to_dict()
            w = vc.get("win", 0)
            t = vc.get("tie", 0)
            l = vc.get("loss", 0)
            print(f"  {col:14s}: {w} wins / {t} ties / {l} losses")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate decision engines vs baselines and search")
    parser.add_argument("--runs", type=int, default=10, help="Runs per median for engine evaluation")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout per execution")
    parser.add_argument("--cpu", type=int, default=2, help="CPU core for taskset")
    parser.add_argument("--skip-exec", action="store_true", help="Summarize existing CSVs without running clang/opt")
    args = parser.parse_args()

    if not engine_mod.PREDICTIONS_CSV.exists():
        print(f"Missing {engine_mod.PREDICTIONS_CSV}. Run `python scripts/engine.py` first.", file=sys.stderr)
        return 1

    try:
        df = evaluate_predictions(
            runs=args.runs, timeout=args.timeout, cpu_core=args.cpu, skip_exec=args.skip_exec
        )
    except RuntimeError as exc:
        print(f"[TOOLCHAIN ERROR] {exc}", file=sys.stderr)
        return 2

    cols = [
        "program",
        "o2_runtime",
        "o3_runtime",
        "search_runtime",
        "v1_runtime",
        "v2_runtime",
        "v1_speedup_vs_o2",
        "v2_speedup_vs_o2",
        "v1_correct",
        "v2_correct",
    ]
    print(df[cols].to_string(index=False))
    print("\nWins / Ties / Losses (+/-1% tie band):")
    print_wtl_summary(df)

    charts = plot_charts(df)
    print(f"\nSaved evaluation summary to {EVAL_CSV}")
    for c in charts:
        print(f"Saved chart: {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
