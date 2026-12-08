#!/usr/bin/env python3
"""
Steps 5-7 (Unseen PolyBench Evaluation):
  - Step 5: Run fixed add-on strategies (o2_fusion, o2_distribute, o2_fusion_dist,
            o2_interchange) with NO per-program search, 15 interleaved runs vs -O2,
            saving results/unseen/fixed_strategies.csv.
  - Step 6: Summarize per-program and overall W/T/L (>5% band) + geomean across
            search, v1, v2, and fixed strategies, and plot unseen speedup charts.
  - Step 7: Print honest claim verdict.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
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
import evaluate  # noqa: E402
import search as search_mod  # noqa: E402

FIXED_STRATEGIES = ["o2_fusion", "o2_distribute", "o2_fusion_dist", "o2_interchange"]


def run_fixed_strategies(
    bench_dir: Path,
    out_csv: Path,
    runs: int = 15,
    timeout: float = 30.0,
    cpu_core: int = 2,
    seed: int = 42,
) -> pd.DataFrame:
    """Apply fixed strategies (no search) to every unseen benchmark and validate interleaved vs -O2."""
    clang_path, opt_path = bench.check_toolchain()
    programs = bench.discover_benchmarks(bench_dir)
    if not programs:
        raise FileNotFoundError(f"No .c files found in {bench_dir}")

    rows: List[Dict[str, object]] = []
    exe_ext = ".exe" if os.name == "nt" else ""

    for idx, src_path in enumerate(programs):
        prog = src_path.stem
        ref_chk, _, _, _ = bench.get_reference(
            src_path, opt_flag="-O2", clang_path=clang_path, timeout=timeout, cpu_core=cpu_core
        )

        with tempfile.TemporaryDirectory(prefix=f"fixed_{prog}_") as tmpdir:
            tmp = Path(tmpdir)
            ll_path = tmp / f"{prog}.ll"
            bench.compile_to_ir(src_path, ll_path, clang_path=clang_path, timeout=max(60.0, timeout))
            try:
                o2_pipeline = bench.get_o2_pipeline_string(ll_path, opt_path=opt_path)
            except subprocess.SubprocessError:
                o2_pipeline = "default<O2>"

            built_exes: Dict[str, Path] = {}
            text_sizes: Dict[str, float] = {}
            compile_times: Dict[str, float] = {}

            specs = {"o2": "-O2"}
            for strat in FIXED_STRATEGIES:
                specs[strat] = search_mod.apply_strategy(o2_pipeline, strat)

            for label, p_str in specs.items():
                exe_path = tmp / f"{prog}_{label}{exe_ext}"
                try:
                    ct = bench.build_executable(
                        src_path=src_path,
                        passes_or_flag=p_str,
                        exe_path=exe_path,
                        ll_path=ll_path,
                        clang_path=clang_path,
                        opt_path=opt_path,
                        timeout=max(60.0, timeout),
                    )
                    built_exes[label] = exe_path
                    text_sizes[label] = bench.get_text_size(exe_path)
                    compile_times[label] = round(ct, 6)
                except (subprocess.SubprocessError, OSError) as exc:
                    print(f"  [warn] {prog} ({label}) failed: {exc}", file=sys.stderr)
                    text_sizes[label] = np.nan
                    compile_times[label] = np.nan

            timings = bench.time_interleaved(
                built_exes, runs=runs, timeout=timeout, cpu_core=cpu_core, seed=seed + idx
            )
            o2_med, o2_sp, _ = timings["o2"]

            for strat in FIXED_STRATEGIES:
                if strat in timings:
                    med, sp, chk = timings[strat]
                    ok = bench.checksums_match(chk, ref_chk)
                    speedup = round(o2_med / med, 4) if (ok and med > 0) else np.nan
                    verdict = evaluate.classify_wtl(med, o2_med, tol=0.05) if ok else "loss"
                else:
                    med, sp, ok, speedup, verdict = np.nan, np.nan, False, np.nan, "loss"

                rows.append({
                    "program": prog,
                    "strategy": strat,
                    "o2_runtime": round(o2_med, 6),
                    "o2_spread": round(o2_sp, 6),
                    "runtime": round(med, 6) if np.isfinite(med) else np.nan,
                    "spread": round(sp, 6) if np.isfinite(sp) else np.nan,
                    "speedup_vs_o2": speedup,
                    "o2_size": text_sizes.get("o2", np.nan),
                    "size": text_sizes.get(strat, np.nan),
                    "compile_time": compile_times.get(strat, np.nan),
                    "correct": bool(ok),
                    "vs_o2": verdict,
                })

        summary_line = " | ".join(
            f"{r['strategy']}={r['speedup_vs_o2']}x({r['vs_o2']})"
            for r in rows[-len(FIXED_STRATEGIES):]
        )
        print(f"[fixed] {prog:16s} | -O2={o2_med:.4f}s | {summary_line}")

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved fixed-strategy results to {out_csv}")
    return df


def plot_unseen_charts(eval_df: pd.DataFrame, fixed_df: pd.DataFrame, out_dir: Path) -> List[Path]:
    """Generate unseen benchmark speedup charts for search/v1/v2 and fixed strategies."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    if len(eval_df) > 0:
        programs = eval_df["program"].tolist()
        x = np.arange(len(programs))
        w = 0.21
        fig, ax = plt.subplots(figsize=(max(10, len(programs) * 0.8), 5))
        ax.bar(x - 1.5 * w, eval_df["o3_speedup_vs_o2"].fillna(0), w, label="-O3")
        ax.bar(x - 0.5 * w, eval_df["search_speedup_vs_o2"].fillna(0), w, label="Search (in-sample)")
        ax.bar(x + 0.5 * w, eval_df["v1_speedup_vs_o2"].fillna(0), w, label="Engine v1 (Rules)")
        ax.bar(x + 1.5 * w, eval_df["v2_speedup_vs_o2"].fillna(0), w, label="Engine v2 (Out-of-sample ML)")
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(programs, rotation=35, ha="right")
        ax.set_ylabel("Speedup vs -O2 (higher is better)")
        ax.set_title("Unseen PolyBench Kernels: Speedup vs -O2 (15-Run Interleaved)")
        ax.legend()
        fig.tight_layout()
        p1 = out_dir / "chart_unseen_speedup.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated.append(p1)

    if len(fixed_df) > 0:
        piv = fixed_df.pivot(index="program", columns="strategy", values="speedup_vs_o2")
        programs = piv.index.tolist()
        x = np.arange(len(programs))
        w = 0.20
        fig, ax = plt.subplots(figsize=(max(10, len(programs) * 0.8), 5))
        for idx, strat in enumerate(FIXED_STRATEGIES):
            if strat in piv.columns:
                offset = (idx - 1.5) * w
                ax.bar(x + offset, piv[strat].fillna(0), w, label=strat)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(programs, rotation=35, ha="right")
        ax.set_ylabel("Speedup vs -O2 (higher is better)")
        ax.set_title("Fixed Strategies (Zero Search) on Unseen PolyBench Kernels")
        ax.legend()
        fig.tight_layout()
        p2 = out_dir / "chart_fixed_strategies.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated.append(p2)

    return generated


def summarize_unseen(eval_csv: Path, fixed_csv: Path, out_dir: Path) -> None:
    """Print Step 6 summary tables, geomeans, charts, and Step 7 verdict."""
    eval_df = pd.read_csv(eval_csv) if eval_csv.exists() else pd.DataFrame()
    fixed_df = pd.read_csv(fixed_csv) if fixed_csv.exists() else pd.DataFrame()

    if len(eval_df) > 0:
        cols = [
            c for c in [
                "program", "o2_runtime", "o3_runtime", "search_runtime", "v1_runtime", "v2_runtime",
                "search_speedup_vs_o2", "v1_speedup_vs_o2", "v2_speedup_vs_o2",
                "search_correct", "v1_correct", "v2_correct",
            ]
            if c in eval_df.columns
        ]
        print("=== Unseen Kernels: Per-Program Results ===")
        print(eval_df[cols].to_string(index=False))

        print("\n=== Unseen Methods: Geomean & W/T/L vs -O2 (+/-5%) ===")
        for label, sp_col, wtl_col in [
            ("o3", "o3_speedup_vs_o2", None),
            ("search", "search_speedup_vs_o2", "search_vs_o2"),
            ("v1", "v1_speedup_vs_o2", "v1_vs_o2"),
            ("v2", "v2_speedup_vs_o2", "v2_vs_o2"),
        ]:
            gm = evaluate.geomean(eval_df[sp_col]) if sp_col in eval_df.columns else float("nan")
            if wtl_col and wtl_col in eval_df.columns:
                vc = eval_df[wtl_col].value_counts().to_dict()
                print(
                    f"  {label:14s}: geomean={gm:.3f}x | "
                    f"{vc.get('win', 0)} wins / {vc.get('tie', 0)} ties / {vc.get('loss', 0)} losses"
                )
            else:
                print(f"  {label:14s}: geomean={gm:.3f}x")

    safe_fixed_winners: List[str] = []
    if len(fixed_df) > 0:
        print("\n=== Fixed Strategies (Zero Search): Geomean & W/T/L vs -O2 (+/-5%) ===")
        summary_rows = []
        for strat in FIXED_STRATEGIES:
            sub = fixed_df[fixed_df["strategy"] == strat]
            gm = evaluate.geomean(sub["speedup_vs_o2"])
            vc = sub["vs_o2"].value_counts().to_dict()
            w, t, l = vc.get("win", 0), vc.get("tie", 0), vc.get("loss", 0)
            print(f"  {strat:14s}: geomean={gm:.3f}x | {w} wins / {t} ties / {l} losses")
            summary_rows.append({"strategy": strat, "geomean_vs_o2": round(gm, 4), "wins": w, "ties": t, "losses": l})
            if w > 0 and l == 0:
                safe_fixed_winners.append(strat)
        pd.DataFrame(summary_rows).to_csv(out_dir / "fixed_summary.csv", index=False)

    charts = plot_unseen_charts(eval_df, fixed_df, out_dir)
    for c in charts:
        print(f"Saved chart: {c}")

    # Step 7 verdict
    print("\n=== Step 7 Verdict ===")
    search_wins = int((eval_df["search_vs_o2"] == "win").sum()) if "search_vs_o2" in eval_df.columns else 0
    v1_wins = int((eval_df["v1_vs_o2"] == "win").sum()) if "v1_vs_o2" in eval_df.columns else 0
    v2_wins = int((eval_df["v2_vs_o2"] == "win").sum()) if "v2_vs_o2" in eval_df.columns else 0
    v1_losses = int((eval_df["v1_vs_o2"] == "loss").sum()) if "v1_vs_o2" in eval_df.columns else 0
    v2_losses = int((eval_df["v2_vs_o2"] == "loss").sum()) if "v2_vs_o2" in eval_df.columns else 0

    claims = []
    if search_wins >= 2:
        claims.append(f'Search won on {search_wins} unseen kernels -> "Headroom exists beyond my own kernels."')
    if safe_fixed_winners:
        claims.append(f'Fixed strategy {", ".join(safe_fixed_winners)} won with 0 losses -> "A simple add-on is a safe improvement."')
    if (v1_wins >= 2 and v1_losses == 0) or (v2_wins >= 2 and v2_losses == 0):
        claims.append('v1/v2 won >=2 unseen kernels without losses -> "The selector generalizes."')
    if not claims:
        claims.append('No broad unseen wins -> "The gains are specific to my kernel shapes." (Honest limitation)')
    for c in claims:
        print(f"  - {c}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Out-of-sample fixed strategies & unseen PolyBench summary")
    parser.add_argument("--bench-dir", type=Path, default=bench.ROOT_DIR / "bench_unseen", help="Unseen C dir")
    parser.add_argument("--results-dir", type=Path, default=bench.RESULTS_DIR / "unseen", help="Unseen results dir")
    parser.add_argument("--runs", type=int, default=15, help="Interleaved runs per strategy (default: 15)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout per execution")
    parser.add_argument("--cpu", type=int, default=2, help="CPU core for affinity pinning")
    parser.add_argument("--skip-fixed", action="store_true", help="Skip running fixed strategies; only summarize existing CSVs")
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    fixed_csv = args.results_dir / "fixed_strategies.csv"
    eval_csv = args.results_dir / "eval_summary.csv"

    try:
        if not args.skip_fixed:
            run_fixed_strategies(args.bench_dir, fixed_csv, runs=args.runs, timeout=args.timeout, cpu_core=args.cpu)
        summarize_unseen(eval_csv, fixed_csv, args.results_dir)
        return 0
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
