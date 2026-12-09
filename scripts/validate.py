#!/usr/bin/env python3
"""
Interleaved validation step:
Re-times -O2, -O3, search winner (best.csv), engine v1, and engine v2 interleaved
for 15+ runs per benchmark to eliminate thermal/VM drift and winner's curse.

Can run:
  - Full validation across all programs in predictions.csv / best.csv
  - Targeted headroom gate on specific programs, e.g.:
      python scripts/validate.py --programs mvt_800 mvt_row mvt gemm_256 mm_ikj jacobi_2d --only-search --runs 15

Outputs results/validated.csv with median ± spread (half-IQR), spread %, .text size,
compile time, and correctness for every configuration.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench  # noqa: E402
import engine as engine_mod  # noqa: E402
import search as search_mod  # noqa: E402

VALIDATED_CSV = bench.RESULTS_DIR / "validated.csv"


def _spread_pct(spread: float, runtime: float) -> float:
    """Return half-IQR spread as a percentage of median runtime."""
    if not np.isfinite(spread) or not np.isfinite(runtime) or runtime <= 0:
        return float("nan")
    return round(100.0 * spread / runtime, 2)


def validate_all(
    runs: int = 15,
    timeout: float = 30.0,
    cpu_core: int = 2,
    seed: int = 42,
    programs_filter: Optional[List[str]] = None,
    bench_dir: Path = bench.BENCH_DIR,
    ref_flag: str = "-O0",
    best_csv: Path = search_mod.BEST_CSV,
    predictions_csv: Path = engine_mod.PREDICTIONS_CSV,
    only_search: bool = False,
    output_csv: Path = VALIDATED_CSV,
) -> pd.DataFrame:
    """Build and interleaved-time -O2, -O3, search, v1, and v2 across selected benchmarks."""
    clang_path, opt_path = bench.check_toolchain()

    preds_df = pd.read_csv(predictions_csv) if predictions_csv.exists() else pd.DataFrame()
    best_df = pd.read_csv(best_csv) if best_csv.exists() else pd.DataFrame()

    if len(preds_df) == 0 and len(best_df) == 0:
        raise FileNotFoundError(
            f"Neither {predictions_csv} nor {best_csv} exists. Run search.py or engine.py first."
        )

    preds_map = preds_df.set_index("program").to_dict(orient="index") if len(preds_df) > 0 else {}
    best_map = best_df.set_index("program").to_dict(orient="index") if len(best_df) > 0 else {}

    if programs_filter:
        program_list = [p.removesuffix(".c") for p in programs_filter]
    elif len(preds_df) > 0:
        program_list = preds_df["program"].astype(str).tolist()
    else:
        program_list = best_df["program"].astype(str).tolist()

    rows: List[Dict[str, object]] = []
    exe_ext = ".exe" if os.name == "nt" else ""

    for idx, prog in enumerate(program_list):
        pred_rec = preds_map.get(prog, {})
        best_info = best_map.get(prog, {})
        family = str(
            pred_rec.get("family")
            or best_info.get("family")
            or bench.get_kernel_family(prog)
        )
        src_path = bench_dir / f"{prog}.c"
        if not src_path.exists():
            print(f"  [skip] Missing source file {src_path}", file=sys.stderr)
            continue

        ref_chk, _, _, _ = bench.get_reference(
            src_path, opt_flag=ref_flag, clang_path=clang_path, timeout=timeout, cpu_core=cpu_core
        )

        search_passes = str(best_info.get("best_passes", "") or "")
        v1_passes = "" if only_search else str(pred_rec.get("v1_passes", "") or "")
        v2_passes = "" if only_search else str(pred_rec.get("v2_passes", "") or "")

        configs_spec = {
            "o2": "-O2",
            "o3": "-O3",
            "search": search_passes,
            "v1": v1_passes,
            "v2": v2_passes,
        }

        with tempfile.TemporaryDirectory(prefix=f"val_{prog}_") as tmpdir:
            tmp = Path(tmpdir)
            ll_path = tmp / f"{prog}.ll"
            bench.compile_to_ir(src_path, ll_path, clang_path=clang_path, timeout=max(60.0, timeout))

            built_exes: Dict[str, Path] = {}
            compile_times: Dict[str, float] = {}
            text_sizes: Dict[str, float] = {}

            for label, p_str in configs_spec.items():
                if not p_str or p_str == "nan":
                    compile_times[label] = np.nan
                    text_sizes[label] = np.nan
                    continue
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
                    compile_times[label] = round(ct, 6)
                    text_sizes[label] = bench.get_text_size(exe_path)
                except (subprocess.SubprocessError, OSError) as exc:
                    print(f"  [warn] {prog} ({label}) build failed: {exc}", file=sys.stderr)
                    compile_times[label] = np.nan
                    text_sizes[label] = np.nan

            timings = bench.time_interleaved(
                built_exes, runs=runs, timeout=timeout, cpu_core=cpu_core, seed=seed + idx
            )

            row: Dict[str, object] = {
                "program": prog,
                "family": family,
                "v1_strategy": "" if only_search else str(pred_rec.get("v1_strategy", "")),
                "v2_strategy": "" if only_search else str(pred_rec.get("v2_strategy", "")),
                "search_strategy": str(best_info.get("best_strategy", "")),
            }
            for label in ["o2", "o3", "search", "v1", "v2"]:
                if label in timings:
                    med, sp, chk = timings[label]
                    ok = bench.checksums_match(chk, ref_chk)
                    row[f"{label}_runtime"] = round(med, 6)
                    row[f"{label}_spread"] = round(sp, 6)
                    row[f"{label}_spread_pct"] = _spread_pct(sp, med)
                    row[f"{label}_correct"] = bool(ok)
                else:
                    row[f"{label}_runtime"] = np.nan
                    row[f"{label}_spread"] = np.nan
                    row[f"{label}_spread_pct"] = np.nan
                    row[f"{label}_correct"] = False
                row[f"{label}_size"] = text_sizes[label]
                row[f"{label}_compile_time"] = compile_times[label]

            o2_rt = float(row["o2_runtime"]) if np.isfinite(row["o2_runtime"]) else np.nan
            o3_rt = float(row["o3_runtime"]) if np.isfinite(row["o3_runtime"]) else np.nan
            for label in ["o3", "search", "v1", "v2"]:
                rt = float(row[f"{label}_runtime"]) if np.isfinite(row[f"{label}_runtime"]) else np.nan
                row[f"{label}_speedup_vs_o2"] = (
                    round(o2_rt / rt, 4)
                    if (np.isfinite(o2_rt) and np.isfinite(rt) and rt > 0 and row[f"{label}_correct"])
                    else np.nan
                )
            for label in ["search", "v1", "v2"]:
                rt = float(row[f"{label}_runtime"]) if np.isfinite(row[f"{label}_runtime"]) else np.nan
                row[f"{label}_speedup_vs_o3"] = (
                    round(o3_rt / rt, 4)
                    if (np.isfinite(o3_rt) and np.isfinite(rt) and rt > 0 and row[f"{label}_correct"])
                    else np.nan
                )

            rows.append(row)
            s_sp = row["search_speedup_vs_o2"]
            s_pct = row["search_spread_pct"]
            o2_pct = row["o2_spread_pct"]
            print(
                f"[validate] {prog:12s} | -O2={row['o2_runtime']:.4f}s (±{o2_pct}%) | "
                f"search={row['search_runtime']}s (±{s_pct}%) | "
                f"speedup={s_sp}x | v1={row['v1_speedup_vs_o2']}x | v2={row['v2_speedup_vs_o2']}x"
            )

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nSaved interleaved validation table ({runs} runs) to {output_csv}")

    # Decision check on search vs -O2 (>=5% speedup AND non-overlapping IQR spreads)
    if len(df) > 0 and df["search_runtime"].notna().any():
        real_wins = df[
            (df["search_correct"] == True)
            & (df["search_speedup_vs_o2"] >= 1.05)
            & ((df["search_runtime"] + df["search_spread"]) < (df["o2_runtime"] - df["o2_spread"]))
        ]
        n_real = len(real_wins)
        n_tot = int(df["search_runtime"].notna().sum())
        print(f"\n[Headroom Check] Real wins (>=1.05x vs -O2, non-overlapping IQR): {n_real}/{n_tot}")
        if n_real >= 3:
            print("[Verdict] Wins are REAL. Continue with -O2+rules selector + LOFO v2.")
        elif n_real >= 2:
            print("[Verdict] MIXED (2 real wins). Narrow class win; inspect per-family results.")
        else:
            print(
                "[Verdict] Headroom was NOISE (<2 real wins). Pivot to compile-time / .text size / per-function target."
            )
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Interleaved 15-run validation of configurations")
    parser.add_argument("--runs", type=int, default=15, help="Interleaved runs per config (default: 15)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout per execution")
    parser.add_argument("--cpu", type=int, default=2, help="CPU core for affinity pinning")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for interleaving order")
    parser.add_argument(
        "--programs",
        nargs="+",
        help="Optional subset of benchmark names (e.g. --programs mvt_800 mvt_row mvt gemm_256 mm_ikj jacobi_2d)",
    )
    parser.add_argument("--bench-dir", type=Path, default=bench.BENCH_DIR, help="Directory containing .c benchmarks")
    parser.add_argument("--ref-flag", type=str, default="O0", help="Reference flag for output check (O0 or O2)")
    parser.add_argument("--best", type=Path, default=search_mod.BEST_CSV, help="Path to best.csv")
    parser.add_argument("--predictions", type=Path, default=engine_mod.PREDICTIONS_CSV, help="Path to predictions.csv")
    parser.add_argument("--only-search", action="store_true", help="Only validate -O2, -O3, and search (skip v1/v2)")
    parser.add_argument("--output", type=Path, default=VALIDATED_CSV, help="Output CSV path")
    args = parser.parse_args()

    try:
        validate_all(
            runs=args.runs,
            timeout=args.timeout,
            cpu_core=args.cpu,
            seed=args.seed,
            programs_filter=args.programs,
            bench_dir=args.bench_dir,
            ref_flag=bench.normalize_opt_flag(args.ref_flag),
            best_csv=args.best,
            predictions_csv=args.predictions,
            only_search=args.only_search,
            output_csv=args.output,
        )
        return 0
    except FileNotFoundError as exc:
        print(f"[INPUT ERROR] {exc}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"[TOOLCHAIN ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
