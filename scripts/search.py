#!/usr/bin/env python3
"""
Step 6: Pass sequence search seeded from the real -O2 pipeline + opportunity passes.

Strategy:
  1. Seed from `opt -O2 -print-pipeline-passes` (guaranteed >= -O2 baseline).
  2. Test targeted mutations of the -O2 pipeline:
       - inject opportunity passes not in -O3: loop-interchange, loop-unroll-and-jam,
         loop-distribute, loop-fusion, loop-load-elim
       - insert/reorder cleanup & loop passes before loop-vectorize
       - ablate heavy passes (e.g., loop-unroll, slp-vectorizer) when they hurt
  3. Also sample compact custom sequences from PASS_POOL (wrapped safely in cgscc/function).
  4. Apply greedy refinement on top candidates.
  5. Save best sequence per program to results/best.csv.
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

OPPORTUNITY_PASSES: List[str] = [
    "loop-interchange",
    "loop-unroll-and-jam",
    "loop-distribute",
    "loop-fusion",
    "loop-load-elim",
]

PASS_POOL: List[str] = [
    "sroa",
    "instcombine",
    "simplifycfg",
    "gvn",
    "loop-mssa(licm)",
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
    "ipsccp",
    "jump-threading",
    "correlated-propagation",
    "loop-deletion",
    *OPPORTUNITY_PASSES,
]

LOOP_PASSES = {
    "loop-mssa(licm)",
    "licm",
    "loop-unroll",
    "indvars",
    "loop-rotate",
    "loop-interchange",
    "loop-unroll-and-jam",
}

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


def format_custom_sequence(seq: List[str], add_loop_prep: bool = True) -> str:
    """
    Format a custom list of passes into a valid LLVM New Pass Manager pipeline string.
    Separates CGSCC pass `inline` into `cgscc(inline),function(...)` so it never clashes
    with function/loop-mssa passes.
    """
    has_inline = any(p == "inline" for p in seq)
    fn_seq = [p for p in seq if p != "inline"]
    if not fn_seq:
        return "cgscc(inline)"

    out: List[str] = []
    inserted_loop_prep = False
    for p in fn_seq:
        if add_loop_prep and p in LOOP_PASSES and not inserted_loop_prep:
            out.extend(["loop-simplify", "lcssa"])
            inserted_loop_prep = True
        out.append(p)

    fn_str = ",".join(out)
    if has_inline:
        return f"cgscc(inline),function({fn_str})"
    return fn_str


def inject_before_vectorize(o2_pipeline: str, extra_passes: List[str]) -> str:
    """Insert `extra_passes` right before `loop-vectorize` inside the expanded -O2 pipeline."""
    marker = "loop-vectorize"
    idx = o2_pipeline.find(marker)
    if idx == -1:
        return f"{o2_pipeline},function(loop-simplify,lcssa,{','.join(extra_passes)})"
    insertion = f"loop-simplify,lcssa,{','.join(extra_passes)},"
    return o2_pipeline[:idx] + insertion + o2_pipeline[idx:]


def inject_early_loop_stage(o2_pipeline: str, extra_passes: List[str]) -> str:
    """Insert `extra_passes` before the first `loop-mssa(` inside the expanded -O2 pipeline."""
    marker = "loop-mssa("
    idx = o2_pipeline.find(marker)
    if idx == -1:
        return inject_before_vectorize(o2_pipeline, extra_passes)
    insertion = f"loop-simplify,lcssa,{','.join(extra_passes)},"
    return o2_pipeline[:idx] + insertion + o2_pipeline[idx:]


def mutate_o2_pipeline(o2_pipeline: str, rng: random.Random) -> str:
    """Generate a targeted mutation of the expanded -O2 pipeline."""
    mode = rng.choice(["opp_before_vec", "opp_early", "ablate_unroll", "o1_plus_opp", "o2_plus_tail"])
    opp = rng.sample(OPPORTUNITY_PASSES, k=rng.randint(1, 2))

    if mode == "opp_before_vec":
        return inject_before_vectorize(o2_pipeline, opp)
    if mode == "opp_early":
        return inject_early_loop_stage(o2_pipeline, opp)
    if mode == "ablate_unroll":
        mutated = o2_pipeline.replace("loop-unroll<O2>,", "").replace(",loop-unroll<O2>", "")
        if rng.random() < 0.5:
            mutated = inject_before_vectorize(mutated, [rng.choice(OPPORTUNITY_PASSES)])
        return mutated
    if mode == "o1_plus_opp":
        tail = ["loop-simplify", "lcssa", *opp, "loop-vectorize", "slp-vectorizer", "instcombine", "simplifycfg"]
        return f"default<O1>,function({','.join(tail)})"
    return f"{o2_pipeline},function(loop-simplify,lcssa,{','.join(opp)},instcombine,simplifycfg)"


def score_row(row: Dict[str, object], target: str) -> float:
    """Lower score is better."""
    if target == "size":
        return float(row["size"])
    return float(row["runtime"])


def evaluate_pass_string(
    src_path: Path,
    ll_path: Path,
    pass_str: str,
    ref_checksum: str,
    runs: int,
    timeout: float,
    cpu_core: int,
    clang_path: str,
    opt_path: str,
    debug_errors: bool = False,
) -> Optional[Dict[str, object]]:
    """Run opt+clang+execute for a pass string, returning None on error or checksum mismatch."""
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
        if debug_errors:
            print(f"    [mismatch] {pass_str[:80]}", file=sys.stderr)
        return None
    except subprocess.CalledProcessError as exc:
        if debug_errors:
            err = (exc.stderr or "").strip().splitlines()
            msg = err[-1] if err else str(exc)
            print(f"    [opt/clang err] {msg} | passes={pass_str[:80]}", file=sys.stderr)
        return None
    except (subprocess.SubprocessError, OSError) as exc:
        if debug_errors:
            print(f"    [exec err] {exc}", file=sys.stderr)
        return None


def search_program(
    src_path: Path,
    n_trials: int = 80,
    min_len: int = 6,
    max_len: int = 12,
    greedy_steps: int = 4,
    search_runs: int = 3,
    verify_runs: int = 10,
    timeout: float = 30.0,
    cpu_core: int = 2,
    target: str = "runtime",
    seed: int = 42,
    debug_errors: bool = False,
    clang_path: str = "clang",
    opt_path: str = "opt",
) -> Dict[str, object]:
    """Run -O2 seeded mutations + random/greedy search on a single benchmark."""
    rng = random.Random(seed)
    prog_name = src_path.stem
    print(f"\n[search] === {prog_name} (target={target}, trials={n_trials}) ===")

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
    print(
        f"  Baselines: -O2={o2_row['runtime']:.4f}s ({o2_row['size']}B), "
        f"-O3={o3_row['runtime']:.4f}s ({o3_row['size']}B)"
    )

    best_passes = "default<O2>"
    best_row: Optional[Dict[str, object]] = None
    best_score = float("inf")
    seen = set()
    valid_trials = 0
    failed_trials = 0

    with tempfile.TemporaryDirectory(prefix=f"search_{prog_name}_") as tmpdir:
        ll_path = Path(tmpdir) / f"{prog_name}.ll"
        bench.compile_to_ir(src_path, ll_path, clang_path=clang_path, timeout=max(60.0, timeout))

        try:
            o2_pipeline = bench.get_o2_pipeline_string(ll_path, opt_path=opt_path)
        except subprocess.SubprocessError:
            o2_pipeline = "default<O2>"

        # Deterministic high-value seeds first (guarantees search >= -O2)
        deterministic_seeds: List[str] = [
            o2_pipeline,
            "default<O2>",
            "default<Os>",
            "default<O1>,function(loop-simplify,lcssa,loop-interchange,loop-vectorize,slp-vectorizer,instcombine,simplifycfg)",
        ]
        for opp in OPPORTUNITY_PASSES:
            deterministic_seeds.append(inject_before_vectorize(o2_pipeline, [opp]))
            deterministic_seeds.append(inject_early_loop_stage(o2_pipeline, [opp]))
        deterministic_seeds.append(
            inject_before_vectorize(o2_pipeline, ["loop-interchange", "loop-unroll-and-jam"])
        )
        deterministic_seeds.append(
            inject_before_vectorize(o2_pipeline, ["loop-distribute", "loop-fusion", "loop-load-elim"])
        )

        # Build full candidate list: deterministic seeds + ~60% O2 mutations + ~40% custom sequences
        candidates: List[str] = list(deterministic_seeds)
        for i in range(n_trials):
            if i < int(n_trials * 0.6):
                candidates.append(mutate_o2_pipeline(o2_pipeline, rng))
            else:
                length = rng.randint(min_len, max_len)
                seq = [rng.choice(PASS_POOL) for _ in range(length)]
                candidates.append(format_custom_sequence(seq, add_loop_prep=True))

        for idx, pass_str in enumerate(candidates):
            if pass_str in seen:
                continue
            seen.add(pass_str)

            row = evaluate_pass_string(
                src_path,
                ll_path,
                pass_str,
                ref_checksum,
                search_runs,
                timeout,
                cpu_core,
                clang_path,
                opt_path,
                debug_errors=debug_errors,
            )
            if row is None:
                failed_trials += 1
                continue

            valid_trials += 1
            sc = score_row(row, target)
            if sc < best_score:
                best_score = sc
                best_passes = pass_str
                best_row = row
                tag = "seed" if idx < len(deterministic_seeds) else f"trial {idx - len(deterministic_seeds) + 1}"
                label = pass_str if len(pass_str) <= 90 else f"{pass_str[:45]}...{pass_str[-40:]}"
                print(f"  [{tag:10s}] new best: {row['runtime']:.4f}s ({row['size']}B) | {label}")

        # Greedy tail refinement: append/inject helpful passes on top of current best
        for step in range(greedy_steps):
            improved = False
            step_best_passes = best_passes
            step_best_score = best_score
            step_best_row = best_row

            greedy_pool = OPPORTUNITY_PASSES + ["instcombine", "simplifycfg", "gvn", "loop-unroll", "slp-vectorizer", "dce"]
            for cand_pass in greedy_pool:
                if best_passes.startswith("annotation2metadata") or "loop-vectorize" in best_passes:
                    cand_str = inject_before_vectorize(best_passes, [cand_pass])
                else:
                    cand_str = f"{best_passes},function({cand_pass})"
                if cand_str in seen:
                    continue
                seen.add(cand_str)

                row = evaluate_pass_string(
                    src_path, ll_path, cand_str, ref_checksum, search_runs, timeout, cpu_core, clang_path, opt_path
                )
                if row is None:
                    failed_trials += 1
                    continue
                valid_trials += 1
                sc = score_row(row, target)
                if sc < step_best_score * 0.99:
                    step_best_score = sc
                    step_best_passes = cand_str
                    step_best_row = row
                    improved = True

            if improved and step_best_row is not None:
                best_passes = step_best_passes
                best_score = step_best_score
                best_row = step_best_row
                print(f"  [greedy {step+1}] improved -> {best_row['runtime']:.4f}s ({best_row['size']}B)")
            else:
                break

        # Final verification with verify_runs (10x median)
        verified_row = bench.benchmark_config(
            src_path=src_path,
            passes_or_flag=best_passes,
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
        "best_passes": best_passes,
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
    parser = argparse.ArgumentParser(description="-O2 seeded + random/greedy LLVM pass search")
    parser.add_argument("--program", type=Path, help="Optional single benchmark .c file")
    parser.add_argument("--trials", type=int, default=80, help="Randomized trials per program on top of -O2 seeds")
    parser.add_argument("--min-len", type=int, default=6, help="Minimum custom pass sequence length")
    parser.add_argument("--max-len", type=int, default=12, help="Maximum custom pass sequence length")
    parser.add_argument("--greedy-steps", type=int, default=3, help="Max greedy refinement steps")
    parser.add_argument("--search-runs", type=int, default=3, help="Runs per candidate during search")
    parser.add_argument("--verify-runs", type=int, default=10, help="Runs to verify final best sequence")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout per execution")
    parser.add_argument("--cpu", type=int, default=2, help="CPU core for affinity pinning")
    parser.add_argument("--target", choices=["runtime", "size"], default="runtime", help="Optimization target")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--debug-errors", action="store_true", help="Print opt/clang stderr on failed trials")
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
            n_trials=args.trials,
            min_len=args.min_len,
            max_len=args.max_len,
            greedy_steps=args.greedy_steps,
            search_runs=args.search_runs,
            verify_runs=args.verify_runs,
            timeout=args.timeout,
            cpu_core=args.cpu,
            target=args.target,
            seed=args.seed + idx,
            debug_errors=args.debug_errors,
            clang_path=clang_path,
            opt_path=opt_path,
        )
        rows.append(res)
        write_best_csv(rows, csv_path=args.output)

    beats_o3 = sum(1 for r in rows if float(r["speedup_vs_o3"]) > 1.01)
    beats_o2 = sum(1 for r in rows if float(r["speedup_vs_o2"]) > 1.01)
    print(f"\n[summary] Saved {len(rows)} rows to {args.output}")
    print(f"[summary] Beats -O3 (>1%): {beats_o3}/{len(rows)} | Beats -O2 (>1%): {beats_o2}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
