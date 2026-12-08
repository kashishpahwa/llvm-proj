#!/usr/bin/env python3
"""
Interleaved validation step:
Re-times -O2, -O3, search winner (best.csv), engine v1, and engine v2 interleaved
for 15+ runs per benchmark to eliminate thermal/VM drift and winner's curse.

Outputs results/validated.csv with median ± spread (half-IQR), .text size,
compile time, and correctness for every configuration.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench  # noqa: E402
import engine as engine_mod  # noqa: E402
import search as search_mod  # noqa: E402

VALIDATED_CSV = bench.RESULTS_DIR / "validated.csv"


def validate_all(
    runs: int = 15,
    timeout: float = 30.0,
    cpu_core: int = 2,
    seed: int = 42,
    output_csv: Path = VALIDATED_CSV,
) -> pd.DataFrame:
    """Build and interleaved-time -O2, -O3, search, v1, and v2 across all benchmarks."""
    clang_path, opt_path = bench.check_toolchain()

    preds_df = pd.read_csv(engine_mod.PREDICTIONS_CSV)
    best_df = pd.read_csv(search_mod.BEST_CSV) if search_mod.BEST_CSV.exists() else pd.DataFrame()
    best_map = best_df.set_index("program").to_dict(orient="index") if len(best_df) > 0 else {}

    rows: List[Dict[str, object]] = []
    exe_ext = ".exe" if os.name == "nt" else ""

    for idx, rec in enumerate(preds_df.to_dict(orient="records")):
        prog = str(rec["program"])
        family = str(rec.get("family") or bench.get_kernel_family(prog))
        src_path = bench.BENCH_DIR / f"{prog}.c"
        if not src_path.exists():
            continue

        ref_chk, _, _, _ = bench.get_o0_reference(
            src_path, clang_path=clang_path, timeout=timeout, cpu_core=cpu_core
        )

        best_info = best_map.get(prog, {})
        search_passes = str(best_info.get("best_passes", "") or "")
        v1_passes = str(rec.get("v1_passes", "") or "")
        v2_passes = str(rec.get("v2_passes", "") or "")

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
            text_sizes: Dict[str, int] = {}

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
                "v1_strategy": str(rec.get("v1_strategy", "")),
                "v2_strategy": str(rec.get("v2_strategy", "")),
                "search_strategy": str(best_info.get("best_strategy", "")),
            }
            for label in ["o2", "o3", "search", "v1", "v2"]:
                if label in timings:
                    med, sp, chk = timings[label]
                    ok = bench.checksums_match(chk, ref_chk)
                    row[f"{label}_runtime"] = round(med, 6)
                    row[f"{label}_spread"] = round(sp, 6)
                    row[f"{label}_correct"] = bool(ok)
                else:
                    row[f"{label}_runtime"] = np.nan
                    row[f"{label}_spread"] = np.nan
                    row[f"{label}_correct"] = False
                row[f"{label}_size"] = text_sizes[label]
                row[f"{label}_compile_time"] = compile_times[label]

            o2_rt = float(row["o2_runtime"]) if np.isfinite(row["o2_runtime"]) else np.nan
            o3_rt = float(row["o3_runtime"]) if np.isfinite(row["o3_runtime"]) else np.nan
            for label in ["o3", "search", "v1", "v2"]:
                rt = float(row[f"{label}_runtime"]) if np.isfinite(row[f"{label}_runtime"]) else np.nan
                row[f"{label}_speedup_vs_o2"] = (
                    round(o2_rt / rt, 4) if (np.isfinite(o2_rt) and np.isfinite(rt) and rt > 0 and row[f"{label}_correct"]) else np.nan
                )
            for label in ["search", "v1", "v2"]:
                rt = float(row[f"{label}_runtime"]) if np.isfinite(row[f"{label}_runtime"]) else np.nan
                row[f"{label}_speedup_vs_o3"] = (
                    round(o3_rt / rt, 4) if (np.isfinite(o3_rt) and np.isfinite(rt) and rt > 0 and row[f"{label}_correct"]) else np.nan
                )

            rows.append(row)
            print(
                f"[validate] {prog:15s} ({family:10s}) | "
                f"-O2={row['o2_runtime']:.4f}±{row['o2_spread']:.4f}s | "
                f"search={row['search_speedup_vs_o2']}x | "
                f"v1={row['v1_speedup_vs_o2']}x | "
                f"v2={row['v2_speedup_vs_o2']}x"
            )

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"\nSaved interleaved validation table ({runs} runs) to {output_csv}")
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Interleaved 15-run validation of all configurations")
    parser.add_argument("--runs", type=int, default=15, help="Interleaved runs per config (default: 15)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout per execution")
    parser.add_argument("--cpu", type=int, default=2, help="CPU core for affinity pinning")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for interleaving order")
    parser.add_argument("--output", type=Path, default=VALIDATED_CSV, help="Output CSV path")
    args = parser.parse_args()

    if not engine_mod.PREDICTIONS_CSV.exists():
        print(f"Missing {engine_mod.PREDICTIONS_CSV}. Run `python scripts/engine.py` first.", file=sys.stderr)
        return 1

    try:
        validate_all(runs=args.runs, timeout=args.timeout, cpu_core=args.cpu, seed=args.seed, output_csv=args.output)
        return 0
    except RuntimeError as exc:
        print(f"[TOOLCHAIN ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
