#!/usr/bin/env python3
"""
Step 9: Evaluation & visualization (per-program and per-family).

Consumes results/validated.csv (from interleaved 15-run validate.py; runs validate.py
automatically if missing unless --skip-exec is passed).
Uses a +/-5% tie band so only real wins beyond measurement noise are counted.
Reports per-program table, per-family geomean summary, wins/ties/losses, and 3+ bar charts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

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
import validate as validate_mod  # noqa: E402

EVAL_CSV = bench.RESULTS_DIR / "eval_summary.csv"
FAMILY_CSV = bench.RESULTS_DIR / "eval_by_family.csv"
TIE_TOL = 0.05  # +/- 5% tie band to avoid counting timing noise as wins


def classify_wtl(candidate_rt: float, ref_rt: float, tol: float = TIE_TOL) -> str:
    """Classify candidate vs reference runtime as win, tie, loss, or 'not run'."""
    if not np.isfinite(candidate_rt) or not np.isfinite(ref_rt) or ref_rt <= 0:
        return "not run"
    ratio = candidate_rt / ref_rt
    if ratio < (1.0 - tol):
        return "win"
    if ratio > (1.0 + tol):
        return "loss"
    return "tie"


def geomean(series: pd.Series) -> float:
    """Compute geometric mean over positive finite values."""
    vals = pd.to_numeric(series, errors="coerce").dropna()
    vals = vals[vals > 0]
    if len(vals) == 0:
        return float("nan")
    return float(np.exp(np.mean(np.log(vals))))


def add_wtl_columns(df: pd.DataFrame, tol: float = TIE_TOL) -> pd.DataFrame:
    """Add win/tie/loss classification columns using the +/-tol band."""
    out = df.copy()
    pairs = [
        ("v1_vs_o2", "v1_runtime", "o2_runtime", "v1_correct"),
        ("v2_vs_o2", "v2_runtime", "o2_runtime", "v2_correct"),
        ("search_vs_o2", "search_runtime", "o2_runtime", "search_correct"),
        ("v1_vs_o3", "v1_runtime", "o3_runtime", "v1_correct"),
        ("v2_vs_o3", "v2_runtime", "o3_runtime", "v2_correct"),
        ("search_vs_o3", "search_runtime", "o3_runtime", "search_correct"),
    ]
    for col_name, cand_col, ref_col, ok_col in pairs:
        labels = []
        for r in out.to_dict(orient="records"):
            cand_val = pd.to_numeric(r.get(cand_col, np.nan), errors="coerce")
            ref_val = pd.to_numeric(r.get(ref_col, np.nan), errors="coerce")
            if not np.isfinite(cand_val) or not np.isfinite(ref_val):
                labels.append("not run")
            elif not bool(r.get(ok_col, False)):
                labels.append("loss")
            else:
                labels.append(classify_wtl(float(cand_val), float(ref_val), tol=tol))
        out[col_name] = labels
    return out


def compute_family_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate runtime speedups per kernel family using geometric mean."""
    fam_rows = []
    for family, grp in df.groupby("family", sort=True):
        fam_rows.append(
            {
                "family": family,
                "variants": len(grp),
                "o3_vs_o2_geomean": round(geomean(grp["o3_speedup_vs_o2"]), 4),
                "search_vs_o2_geomean": round(geomean(grp["search_speedup_vs_o2"]), 4),
                "v1_vs_o2_geomean": round(geomean(grp["v1_speedup_vs_o2"]), 4),
                "v2_vs_o2_geomean": round(geomean(grp["v2_speedup_vs_o2"]), 4),
                "search_vs_o3_geomean": round(geomean(grp["search_speedup_vs_o3"]), 4),
                "v1_vs_o3_geomean": round(geomean(grp["v1_speedup_vs_o3"]), 4),
                "v2_vs_o3_geomean": round(geomean(grp["v2_speedup_vs_o3"]), 4),
            }
        )
    return pd.DataFrame(fam_rows)


def plot_charts(df: pd.DataFrame, fam_df: pd.DataFrame, out_dir: Path = bench.RESULTS_DIR) -> List[Path]:
    """Generate bar charts: per-family speedup, per-program speedup, .text size, and compile time."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []
    width = 0.21

    # 1. Per-family geomean speedup vs -O2 (primary summary chart)
    families = fam_df["family"].tolist()
    xf = np.arange(len(families))
    fig, ax = plt.subplots(figsize=(max(10, len(families) * 0.7), 5))
    ax.bar(xf - 1.5 * width, fam_df["o3_vs_o2_geomean"].fillna(0), width, label="-O3")
    ax.bar(xf - 0.5 * width, fam_df["v1_vs_o2_geomean"].fillna(0), width, label="Engine v1 (-O2+rules)")
    ax.bar(xf + 0.5 * width, fam_df["v2_vs_o2_geomean"].fillna(0), width, label="Engine v2 (ML LOFO)")
    ax.bar(xf + 1.5 * width, fam_df["search_vs_o2_geomean"].fillna(0), width, label="Search (-O2 seeded)")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1, label="-O2 baseline (1.0x)")
    ax.set_xticks(xf)
    ax.set_xticklabels(families, rotation=35, ha="right")
    ax.set_ylabel("Geomean Speedup vs -O2 (higher is better)")
    ax.set_title("Per-Family Runtime Speedup Relative to -O2 (15-Run Interleaved)")
    ax.legend()
    fig.tight_layout()
    p0 = out_dir / "chart_family_speedup.png"
    fig.savefig(p0, dpi=150)
    plt.close(fig)
    generated.append(p0)

    # 2. Per-program speedup vs -O2
    programs = df["program"].tolist()
    xp = np.arange(len(programs))
    fig, ax = plt.subplots(figsize=(max(12, len(programs) * 0.45), 5))
    ax.bar(xp - 1.5 * width, df["o3_speedup_vs_o2"].fillna(0), width, label="-O3")
    ax.bar(xp - 0.5 * width, df["v1_speedup_vs_o2"].fillna(0), width, label="Engine v1")
    ax.bar(xp + 0.5 * width, df["v2_speedup_vs_o2"].fillna(0), width, label="Engine v2")
    ax.bar(xp + 1.5 * width, df["search_speedup_vs_o2"].fillna(0), width, label="Search")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(xp)
    ax.set_xticklabels(programs, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Speedup vs -O2 (higher is better)")
    ax.set_title("Per-Program Speedup Relative to -O2")
    ax.legend()
    fig.tight_layout()
    p1 = out_dir / "chart_speedup.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(p1)

    # 3. .text code size (bytes)
    fig, ax = plt.subplots(figsize=(max(12, len(programs) * 0.45), 5))
    ax.bar(xp - 1.5 * width, df["o2_size"].fillna(0), width, label="-O2")
    ax.bar(xp - 0.5 * width, df["o3_size"].fillna(0), width, label="-O3")
    ax.bar(xp + 0.5 * width, df["v1_size"].fillna(0), width, label="Engine v1")
    ax.bar(xp + 1.5 * width, df["v2_size"].fillna(0), width, label="Engine v2")
    ax.set_xticks(xp)
    ax.set_xticklabels(programs, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(".text Section Size (bytes)")
    ax.set_title("Compiled .text Code Size Comparison")
    ax.legend()
    fig.tight_layout()
    p2 = out_dir / "chart_size.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(p2)

    # 4. Compile time (seconds)
    fig, ax = plt.subplots(figsize=(max(12, len(programs) * 0.45), 5))
    ax.bar(xp - 1.5 * width, df["o2_compile_time"].fillna(0), width, label="-O2")
    ax.bar(xp - 0.5 * width, df["o3_compile_time"].fillna(0), width, label="-O3")
    ax.bar(xp + 0.5 * width, df["v1_compile_time"].fillna(0), width, label="Engine v1")
    ax.bar(xp + 1.5 * width, df["v2_compile_time"].fillna(0), width, label="Engine v2")
    ax.set_xticks(xp)
    ax.set_xticklabels(programs, rotation=45, ha="right", fontsize=8)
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
    """Print wins/ties/losses/not-run counts across evaluated columns."""
    for col in ["search_vs_o2", "v1_vs_o2", "v2_vs_o2", "search_vs_o3", "v1_vs_o3", "v2_vs_o3"]:
        if col in df.columns:
            vc = df[col].value_counts().to_dict()
            w = vc.get("win", 0)
            t = vc.get("tie", 0)
            l = vc.get("loss", 0)
            nr = vc.get("not run", 0)
            if nr == len(df):
                print(f"  {col:14s}: not run")
            elif nr > 0:
                print(f"  {col:14s}: {w} wins / {t} ties / {l} losses ({nr} not run)")
            else:
                print(f"  {col:14s}: {w} wins / {t} ties / {l} losses")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate validated runs per program and per family")
    parser.add_argument("--runs", type=int, default=15, help="Interleaved runs if running validate.py")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout per execution")
    parser.add_argument("--cpu", type=int, default=2, help="CPU core for affinity pinning")
    parser.add_argument("--win-tol", type=float, default=TIE_TOL, help="Tie tolerance band (default: 0.05 = +/-5%)")
    parser.add_argument("--validated", type=Path, default=validate_mod.VALIDATED_CSV, help="Path to validated.csv")
    parser.add_argument("--output-dir", type=Path, default=bench.RESULTS_DIR, help="Output directory for CSVs and charts")
    parser.add_argument("--revalidate", action="store_true", help="Force re-running interleaved validate.py")
    parser.add_argument("--skip-exec", action="store_true", help="Only read existing validated.csv")
    args = parser.parse_args()

    validated_csv = args.validated
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_csv = out_dir / "eval_summary.csv"
    family_csv = out_dir / "eval_by_family.csv"

    if args.revalidate or (not validated_csv.exists() and not args.skip_exec):
        if not engine_mod.PREDICTIONS_CSV.exists():
            print(f"Missing {engine_mod.PREDICTIONS_CSV}. Run `python scripts/engine.py` first.", file=sys.stderr)
            return 1
        try:
            validate_mod.validate_all(runs=args.runs, timeout=args.timeout, cpu_core=args.cpu, output_csv=validated_csv)
        except RuntimeError as exc:
            print(f"[TOOLCHAIN ERROR] {exc}", file=sys.stderr)
            return 2

    if not validated_csv.exists():
        print(f"Missing {validated_csv}. Run `python scripts/validate.py` first.", file=sys.stderr)
        return 1

    df = pd.read_csv(validated_csv)
    df = add_wtl_columns(df, tol=args.win_tol)
    fam_df = compute_family_summary(df)

    df.to_csv(eval_csv, index=False)
    fam_df.to_csv(family_csv, index=False)

    cols = [
        c for c in [
            "program",
            "family",
            "o2_runtime",
            "o2_spread",
            "search_speedup_vs_o2",
            "v1_speedup_vs_o2",
            "v2_speedup_vs_o2",
            "search_correct",
            "v1_correct",
            "v2_correct",
        ]
        if c in df.columns and not (c.startswith(("v1_", "v2_", "search_")) and df[c].isna().all())
    ]
    print("=== Per-Program Validated Summary ===")
    print(df[cols].to_string(index=False))

    print("\n=== Per-Family Geomean Speedup vs -O2 ===")
    print(fam_df.to_string(index=False))

    print("\n=== Overall Geomean Speedup vs -O2 (across families) ===")
    print(
        f"  -O3    : {geomean(fam_df['o3_vs_o2_geomean']):.3f}x\n"
        f"  Search : {geomean(fam_df['search_vs_o2_geomean']):.3f}x\n"
        f"  v1     : {geomean(fam_df['v1_vs_o2_geomean']):.3f}x\n"
        f"  v2     : {geomean(fam_df['v2_vs_o2_geomean']):.3f}x"
    )

    print(f"\nWins / Ties / Losses (+/-{int(args.win_tol * 100)}% tie band):")
    print_wtl_summary(df)

    charts = plot_charts(df, fam_df, out_dir=out_dir)
    print(f"\nSaved {eval_csv} and {family_csv}")
    for c in charts:
        print(f"Saved chart: {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
