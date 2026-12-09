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
import os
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
    "family",
    "best_strategy",
    "best_passes",
    "best_runtime",
    "best_spread",
    "best_size",
    "o2_runtime",
    "o2_spread",
    "o3_runtime",
    "speedup_vs_o2",
    "speedup_vs_o3",
    "target",
    "valid_trials",
    "failed_trials",
]


def apply_strategy(o2_pipeline: str, strategy: str) -> str:
    """Map a portable strategy label onto a program's expanded -O2 pipeline."""
    if strategy == "o2_base":
        return o2_pipeline
    if strategy == "o2_interchange":
        return inject_before_vectorize(o2_pipeline, ["loop-interchange"])
    if strategy == "o2_interchange_early":
        return inject_early_loop_stage(o2_pipeline, ["loop-interchange"])
    if strategy == "o2_unroll_jam":
        return inject_before_vectorize(o2_pipeline, ["loop-unroll-and-jam"])
    if strategy == "o2_interchange_jam":
        return inject_before_vectorize(o2_pipeline, ["loop-interchange", "loop-unroll-and-jam"])
    if strategy == "o2_fusion":
        return inject_before_vectorize(o2_pipeline, ["loop-fusion"])
    if strategy == "o2_distribute":
        return inject_before_vectorize(o2_pipeline, ["loop-distribute"])
    if strategy == "o2_load_elim":
        return inject_before_vectorize(o2_pipeline, ["loop-load-elim"])
    if strategy == "o2_fusion_dist":
        return inject_before_vectorize(o2_pipeline, ["loop-distribute", "loop-fusion", "loop-load-elim"])
    if strategy == "o2_ablate_unroll":
        return o2_pipeline.replace("loop-unroll<O2>,", "").replace(",loop-unroll<O2>", "")
    return o2_pipeline


def infer_strategy_label(pass_str: str, o2_pipeline: str) -> str:
    """Infer strategy label for a mutated/custom pass pipeline."""
    for strat in [
        "o2_base",
        "o2_interchange",
        "o2_interchange_early",
        "o2_unroll_jam",
        "o2_interchange_jam",
        "o2_fusion",
        "o2_distribute",
        "o2_load_elim",
        "o2_fusion_dist",
        "o2_ablate_unroll",
    ]:
        if pass_str == apply_strategy(o2_pipeline, strat):
            return strat
    for opp, strat in [
        ("loop-interchange", "o2_interchange"),
        ("loop-unroll-and-jam", "o2_unroll_jam"),
        ("loop-fusion", "o2_fusion"),
        ("loop-distribute", "o2_distribute"),
        ("loop-load-elim", "o2_load_elim"),
    ]:
        if opp in pass_str:
            return strat
    return "o2_base" if pass_str.startswith("annotation2metadata") or pass_str == "default<O2>" else "custom"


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
    n_trials: int = 40,
    min_len: int = 6,
    max_len: int = 12,
    greedy_steps: int = 3,
    search_runs: int = 3,
    verify_runs: int = 15,
    timeout: float = 30.0,
    cpu_core: int = 2,
    target: str = "runtime",
    seed: int = 42,
    debug_errors: bool = False,
    clang_path: str = "clang",
    opt_path: str = "opt",
    ref_flag: str = "-O0",
    runs_csv: Path = bench.RUNS_CSV,
) -> Dict[str, object]:
    """Run -O2 seeded mutations + random/greedy search + interleaved gate on a single benchmark."""
    rng = random.Random(seed)
    prog_name = src_path.stem
    family = bench.get_kernel_family(prog_name)
    print(f"\n[search] === {prog_name} (family={family}, target={target}, trials={n_trials}) ===")

    ref_checksum, _, _, _ = bench.get_reference(
        src_path, opt_flag=ref_flag, clang_path=clang_path, timeout=timeout, cpu_core=cpu_core
    )

    best_passes = "default<O2>"
    best_strategy = "o2_base"
    best_row: Optional[Dict[str, object]] = None
    best_score = float("inf")
    seen = set()
    valid_trials = 0
    failed_trials = 0

    with tempfile.TemporaryDirectory(prefix=f"search_{prog_name}_") as tmpdir:
        tmp = Path(tmpdir)
        ll_path = tmp / f"{prog_name}.ll"
        bench.compile_to_ir(src_path, ll_path, clang_path=clang_path, timeout=max(60.0, timeout))

        try:
            o2_pipeline = bench.get_o2_pipeline_string(ll_path, opt_path=opt_path)
        except subprocess.SubprocessError:
            o2_pipeline = "default<O2>"

        best_passes = o2_pipeline

        # 1. Named -O2 strategy seeds (guarantees search starts from real -O2)
        named_strategies = [
            "o2_base",
            "o2_interchange",
            "o2_interchange_early",
            "o2_unroll_jam",
            "o2_interchange_jam",
            "o2_fusion",
            "o2_distribute",
            "o2_load_elim",
            "o2_fusion_dist",
            "o2_ablate_unroll",
        ]
        candidates: List[Tuple[str, str]] = [
            (strat, apply_strategy(o2_pipeline, strat)) for strat in named_strategies
        ]
        candidates.append(("o2_base", "default<O2>"))
        candidates.append(("custom", "default<Os>"))

        # 2. Randomized -O2 mutations (75%) + compact custom sequences (25%)
        for i in range(n_trials):
            if i < int(n_trials * 0.75):
                mut = mutate_o2_pipeline(o2_pipeline, rng)
                candidates.append((infer_strategy_label(mut, o2_pipeline), mut))
            else:
                length = rng.randint(min_len, max_len)
                seq = [rng.choice(PASS_POOL) for _ in range(length)]
                candidates.append(("custom", format_custom_sequence(seq, add_loop_prep=True)))

        for idx, (strat, pass_str) in enumerate(candidates):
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
                best_strategy = strat
                best_row = row
                tag = "seed" if idx < len(named_strategies) + 2 else f"trial {idx - len(named_strategies) - 1}"
                print(f"  [{tag:10s}] ({best_strategy:20s}) -> {row['runtime']:.4f}s (.text={row['size']}B)")

        # 3. Greedy tail refinement
        for step in range(greedy_steps):
            improved = False
            step_best_passes = best_passes
            step_best_strategy = best_strategy
            step_best_score = best_score
            step_best_row = best_row

            greedy_pool = OPPORTUNITY_PASSES + ["instcombine", "simplifycfg", "gvn", "loop-unroll", "slp-vectorizer"]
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
                if sc < step_best_score * 0.985:
                    step_best_score = sc
                    step_best_passes = cand_str
                    step_best_strategy = infer_strategy_label(cand_str, o2_pipeline)
                    step_best_row = row
                    improved = True

            if improved and step_best_row is not None:
                best_passes = step_best_passes
                best_strategy = step_best_strategy
                best_score = step_best_score
                best_row = step_best_row
                print(f"  [greedy {step+1}] ({best_strategy}) -> {best_row['runtime']:.4f}s (.text={best_row['size']}B)")
            else:
                break

        # 4. Interleaved confirmation gate (15 runs) against -O2 and -O3 to prevent winner's curse
        exe_ext = ".exe" if os.name == "nt" else ""
        o2_exe = tmp / f"{prog_name}_O2{exe_ext}"
        o3_exe = tmp / f"{prog_name}_O3{exe_ext}"
        cand_exe = tmp / f"{prog_name}_cand{exe_ext}"

        o2_ct = bench.build_executable(src_path, "-O2", o2_exe, clang_path=clang_path, opt_path=opt_path)
        o3_ct = bench.build_executable(src_path, "-O3", o3_exe, clang_path=clang_path, opt_path=opt_path)
        cand_ct = bench.build_executable(
            src_path, best_passes, cand_exe, ll_path=ll_path, clang_path=clang_path, opt_path=opt_path
        )

        interleaved = bench.time_interleaved(
            {"-O2": o2_exe, "-O3": o3_exe, "cand": cand_exe},
            runs=verify_runs,
            timeout=timeout,
            cpu_core=cpu_core,
            seed=seed,
        )
        o2_med, o2_sp, _ = interleaved["-O2"]
        o3_med, _, _ = interleaved["-O3"]
        cand_med, cand_sp, cand_chk = interleaved["cand"]

        cand_size = bench.get_text_size(cand_exe)
        o2_size = bench.get_text_size(o2_exe)
        o3_size = bench.get_text_size(o3_exe)

        # Keep candidate only if valid AND genuinely beats -O2 (otherwise fall back to -O2 seed)
        keep_cand = bench.checksums_match(cand_chk, ref_checksum) and (
            (target == "runtime" and cand_med < o2_med * 0.98)
            or (target == "size" and cand_size < o2_size)
        )
        if not keep_cand and best_passes != o2_pipeline:
            print(
                f"  [gate] Candidate ({cand_med:.4f}s) did not beat -O2 ({o2_med:.4f}s) by >2%; "
                "falling back to -O2 seed."
            )
            best_passes = o2_pipeline
            best_strategy = "o2_base"
            cand_med = o2_med
            cand_sp = o2_sp
            cand_size = o2_size
            cand_ct = o2_ct
        else:
            print(
                f"  [gate] Confirmed {best_strategy}: {cand_med:.4f}±{cand_sp:.4f}s "
                f"vs -O2={o2_med:.4f}±{o2_sp:.4f}s, -O3={o3_med:.4f}s"
            )

        bench.append_run_row({
            "program": prog_name,
            "passes": best_passes,
            "runtime": round(cand_med, 6),
            "size": cand_size,
            "compile_time": round(cand_ct, 6),
            "correct": True,
        }, csv_path=runs_csv)

    return {
        "program": prog_name,
        "family": family,
        "best_strategy": best_strategy,
        "best_passes": best_passes,
        "best_runtime": round(cand_med, 6),
        "best_spread": round(cand_sp, 6),
        "best_size": cand_size,
        "o2_runtime": round(o2_med, 6),
        "o2_spread": round(o2_sp, 6),
        "o3_runtime": round(o3_med, 6),
        "speedup_vs_o2": round(o2_med / cand_med, 4) if cand_med > 0 else 0.0,
        "speedup_vs_o3": round(o3_med / cand_med, 4) if cand_med > 0 else 0.0,
        "target": target,
        "valid_trials": valid_trials,
        "failed_trials": failed_trials,
    }


def write_best_csv(rows: List[Dict[str, object]], csv_path: Path = BEST_CSV, merge_existing: bool = False) -> None:
    """Write best sequences table to results/best.csv (optionally upserting by program)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    final_rows = list(rows)
    if merge_existing and csv_path.exists():
        import pandas as pd
        existing = pd.read_csv(csv_path).to_dict(orient="records")
        new_by_prog = {str(r["program"]): r for r in rows}
        merged = [r for r in existing if str(r.get("program")) not in new_by_prog]
        merged.extend(rows)
        final_rows = merged

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_COLUMNS)
        writer.writeheader()
        for r in final_rows:
            writer.writerow({k: r.get(k, "") for k in BEST_COLUMNS})


def main() -> int:
    parser = argparse.ArgumentParser(description="-O2 seeded + random/greedy LLVM pass search")
    parser.add_argument("--program", type=Path, help="Optional single benchmark .c file")
    parser.add_argument("--programs", nargs="+", help="Optional list of benchmark names (e.g. mvt_800 mm_ikj)")
    parser.add_argument("--bench-dir", type=Path, default=bench.BENCH_DIR, help="Directory containing .c benchmarks")
    parser.add_argument("--ref-flag", type=str, default="O0", help="Reference flag for output check (O0 or O2)")
    parser.add_argument("--runs-csv", type=Path, default=bench.RUNS_CSV, help="Runs CSV log path")
    parser.add_argument("--trials", type=int, default=40, help="Randomized trials per program on top of -O2 seeds")
    parser.add_argument("--min-len", type=int, default=6, help="Minimum custom pass sequence length")
    parser.add_argument("--max-len", type=int, default=12, help="Maximum custom pass sequence length")
    parser.add_argument("--greedy-steps", type=int, default=3, help="Max greedy refinement steps")
    parser.add_argument("--search-runs", type=int, default=3, help="Runs per candidate during search")
    parser.add_argument("--verify-runs", type=int, default=15, help="Interleaved runs to verify final best sequence")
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

    if args.program:
        programs = [args.program]
    elif args.programs:
        programs = [args.bench_dir / f"{p.removesuffix('.c')}.c" for p in args.programs]
    else:
        programs = bench.discover_benchmarks(args.bench_dir)
    if not programs:
        print("No benchmarks found.", file=sys.stderr)
        return 1

    merge_existing = bool(args.program or args.programs)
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
            ref_flag=bench.normalize_opt_flag(args.ref_flag),
            runs_csv=args.runs_csv,
        )
        rows.append(res)
        write_best_csv(rows, csv_path=args.output, merge_existing=merge_existing)

    beats_o3 = sum(1 for r in rows if float(r["speedup_vs_o3"]) > 1.05)
    beats_o2 = sum(1 for r in rows if float(r["speedup_vs_o2"]) > 1.05)
    print(f"\n[summary] Saved {len(rows)} rows to {args.output}")
    print(f"[summary] Beats -O3 (>5%): {beats_o3}/{len(rows)} | Beats -O2 (>5%): {beats_o2}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
