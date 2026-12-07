#!/usr/bin/env python3
"""
Step 6: Pass sequence search (random search + greedy refinement).

Searches over a pool of 15 LLVM passes per benchmark program:
  1. Random search (200-500 sequences of length 5-12)
  2. Greedy refinement (append the pass from the pool that improves the objective most)
  3. Writes best sequence per program to results/best.csv (and logs runs to results/runs.csv).
"""

from __future__ import annotations

import argparse
import csv
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench  # noqa: E402

PASS_POOL: List[str] = [
    "sroa",
    "instcombine",
    "simplifycfg",
    "gvn",
    "licm",
    "loop-unroll",
    "loop-vectorize",
    "slp-vectorizer",
    "inline",
    "mem2reg",
    "early-cse",
    "indvars",
    "loop-rotate",
    "dce",
    "reassociate",
]

LOOP_PASSES = {"licm", "loop-unroll", "indvars", "loop-rotate"}
BEST_CSV = bench.RESULTS_DIR / "best.csv"
BEST_COLUMNS = [
    "program",
    "best_passes",
    "best_runtime",
    "best_size",
    "o2_runtime",
    "o3_runtime",
    "speedup_vs_o2",
    "speedup_vs_o3",
    "target",
    "valid_trials",
    "failed_trials",
]


def prepare_pass_string(seq: List[str], add_loop_prep: bool = True) -> str:
    """Format pass sequence string, optionally inserting loop-simplify,lcssa before first loop pass."""
    if not add_loop_prep:
        return ",".join(seq)
    out: List[str] = []
    inserted_loop_prep = False
    for p in seq:
        if p in LOOP_PASSES and not inserted_loop_prep:
            out.extend(["loop-simplify", "lcssa"])
            inserted_loop_prep = True
        out.append(p)
    return ",".join(out)


def score_row(row: Dict[str, object], target: str) -> float:
    """Lower score is better."""
    if target == "size":
        return float(row["size"])
    return float(row["runtime"])


def evaluate_candidate(
    src_path: Path,
    ll_path: Path,
    pass_seq: List[str],
    ref_checksum: str,
    runs: int,
    timeout: float,
    cpu_core: int,
    clang_path: str,
    opt_path: str,
) -> Optional[Dict[str, object]]:
    """Run opt+clang+execute for a candidate sequence; retry once with loop-simplify,lcssa if needed."""
    for add_prep in (False, True):
        pass_str = prepare_pass_string(pass_seq, add_loop_prep=add_prep)
        try:
            row = bench.benchmark_config(
                src_path=src_path,
                passes_or_flag=pass_str,
                ref_checksum=ref_checksum,
                runs=runs,
                timeout=timeout,
                cpu_core=cpu_core,
                ll_path=ll_path,
                clang_path=clang_path,
                opt_path=opt_path,
            )
            if row["correct"]:
                return row
            return None
        except (subprocess.SubprocessError, OSError):
            continue
    return None


def search_program(
    src_path: Path,
    n_random: int = 250,
    min_len: int = 5,
    max_len: int = 12,
    greedy_steps: int = 4,
    search_runs: int = 3,
    verify_runs: int = 10,
    timeout: float = 30.0,
    cpu_core: int = 2,
    target: str = "runtime",
    seed: int = 42,
    clang_path: str = "clang",
    opt_path: str = "opt",
) -> Dict[str, object]:
    """Run random search + greedy refinement on a single benchmark."""
    rng = random.Random(seed)
    prog_name = src_path.stem
    print(f"\n[search] === {prog_name} (target={target}, random={n_random}) ===")

    ref_checksum, _, _, _ = bench.get_o0_reference(
        src_path, clang_path=clang_path, timeout=timeout, cpu_core=cpu_core
    )
    o2_row = bench.benchmark_config(
        src_path, "-O2", ref_checksum, runs=verify_runs, timeout=timeout, cpu_core=cpu_core,
        clang_path=clang_path, opt_path=opt_path,
    )
    o3_row = bench.benchmark_config(
        src_path, "-O3", ref_checksum, runs=verify_runs, timeout=timeout, cpu_core=cpu_core,
        clang_path=clang_path, opt_path=opt_path,
    )
    print(f"  Baselines: -O2={o2_row['runtime']:.4f}s ({o2_row['size']}B), -O3={o3_row['runtime']:.4f}s ({o3_row['size']}B)")

    best_seq: List[str] = ["sroa", "instcombine", "simplifycfg", "gvn", "dce"]
    best_row: Optional[Dict[str, object]] = None
    best_score = float("inf")
    seen = set()
    valid_trials = 0
    failed_trials = 0

    with tempfile.TemporaryDirectory(prefix=f"search_{prog_name}_") as tmpdir:
        ll_path = Path(tmpdir) / f"{prog_name}.ll"
        bench.compile_to_ir(src_path, ll_path, clang_path=clang_path, timeout=max(60.0, timeout))

        # 1. Random search
        for i in range(n_random):
            length = rng.randint(min_len, max_len)
            seq = [rng.choice(PASS_POOL) for _ in range(length)]
            key = ",".join(seq)
            if key in seen:
                continue
            seen.add(key)

            row = evaluate_candidate(
                src_path, ll_path, seq, ref_checksum, search_runs, timeout, cpu_core, clang_path, opt_path
            )
            if row is None:
                failed_trials += 1
                continue

            valid_trials += 1
            sc = score_row(row, target)
            if sc < best_score:
                best_score = sc
                best_seq = list(seq)
                best_row = row
                print(f"  [rand {i+1:3d}/{n_random}] new best: {row['runtime']:.4f}s | {row['passes']}")

        # 2. Greedy refinement: append the pass from PASS_POOL that helps most
        for step in range(greedy_steps):
            improved = False
            step_best_seq = list(best_seq)
            step_best_score = best_score
            step_best_row = best_row

            for candidate_pass in PASS_POOL:
                cand_seq = best_seq + [candidate_pass]
                row = evaluate_candidate(
                    src_path, ll_path, cand_seq, ref_checksum, search_runs, timeout, cpu_core, clang_path, opt_path
                )
                if row is None:
                    failed_trials += 1
                    continue
                valid_trials += 1
                sc = score_row(row, target)
                if sc < step_best_score * 0.995:  # require >0.5% improvement to avoid noise
                    step_best_score = sc
                    step_best_seq = cand_seq
                    step_best_row = row
                    improved = True

            if improved and step_best_row is not None:
                best_seq = step_best_seq
                best_score = step_best_score
                best_row = step_best_row
                print(f"  [greedy {step+1}] + {best_seq[-1]} -> {best_row['runtime']:.4f}s")
            else:
                break

        # 3. Final verification with full verify_runs (10x)
        final_pass_str = str(best_row["passes"]) if best_row else ",".join(best_seq)
        verified_row = bench.benchmark_config(
            src_path=src_path,
            passes_or_flag=final_pass_str,
            ref_checksum=ref_checksum,
            runs=verify_runs,
            timeout=timeout,
            cpu_core=cpu_core,
            ll_path=ll_path,
            clang_path=clang_path,
            opt_path=opt_path,
        )
        bench.append_run_row(verified_row)

    best_rt = float(verified_row["runtime"])
    best_sz = int(verified_row["size"])
    o2_rt = float(o2_row["runtime"])
    o3_rt = float(o3_row["runtime"])

    return {
        "program": prog_name,
        "best_passes": final_pass_str,
        "best_runtime": round(best_rt, 6),
        "best_size": best_sz,
        "o2_runtime": round(o2_rt, 6),
        "o3_runtime": round(o3_rt, 6),
        "speedup_vs_o2": round(o2_rt / best_rt, 4) if best_rt > 0 else 0.0,
        "speedup_vs_o3": round(o3_rt / best_rt, 4) if best_rt > 0 else 0.0,
        "target": target,
        "valid_trials": valid_trials,
        "failed_trials": failed_trials,
    }


def write_best_csv(rows: List[Dict[str, object]], csv_path: Path = BEST_CSV) -> None:
    """Write best sequences table to results/best.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in BEST_COLUMNS})


def main() -> int:
    parser = argparse.ArgumentParser(description="Random + greedy LLVM pass search")
    parser.add_argument("--program", type=Path, help="Optional single benchmark .c file")
    parser.add_argument("--trials", type=int, default=250, help="Random trials per program (200-500 recommended)")
    parser.add_argument("--min-len", type=int, default=5, help="Minimum pass sequence length")
    parser.add_argument("--max-len", type=int, default=12, help="Maximum pass sequence length")
    parser.add_argument("--greedy-steps", type=int, default=4, help="Max greedy append steps")
    parser.add_argument("--search-runs", type=int, default=3, help="Runs per candidate during search")
    parser.add_argument("--verify-runs", type=int, default=10, help="Runs to verify final best sequence")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout per execution")
    parser.add_argument("--cpu", type=int, default=2, help="CPU core for taskset pinning")
    parser.add_argument("--target", choices=["runtime", "size"], default="runtime", help="Optimization target")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--output", type=Path, default=BEST_CSV, help="Output CSV path")
    args = parser.parse_args()

    try:
        clang_path, opt_path = bench.check_toolchain()
    except RuntimeError as exc:
        print(f"[TOOLCHAIN ERROR] {exc}", file=sys.stderr)
        return 2

    programs = [args.program] if args.program else bench.discover_benchmarks()
    if not programs:
        print("No benchmarks found.", file=sys.stderr)
        return 1

    rows = []
    for idx, src in enumerate(programs):
        res = search_program(
            src_path=src,
            n_random=args.trials,
            min_len=args.min_len,
            max_len=args.max_len,
            greedy_steps=args.greedy_steps,
            search_runs=args.search_runs,
            verify_runs=args.verify_runs,
            timeout=args.timeout,
            cpu_core=args.cpu,
            target=args.target,
            seed=args.seed + idx,
            clang_path=clang_path,
            opt_path=opt_path,
        )
        rows.append(res)
        # Save incrementally so progress is preserved on long runs
        write_best_csv(rows, csv_path=args.output)

    beats_o3 = sum(1 for r in rows if float(r["speedup_vs_o3"]) > 1.0)
    beats_o2 = sum(1 for r in rows if float(r["speedup_vs_o2"]) > 1.0)
    print(f"\n[summary] Saved {len(rows)} rows to {args.output}")
    print(f"[summary] Beats -O3: {beats_o3}/{len(rows)} | Beats -O2: {beats_o2}/{len(rows)}")
    if beats_o3 == 0:
        print("[checkpoint] None beat -O3 on runtime; consider pivoting with --target size or comparing against -O2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
