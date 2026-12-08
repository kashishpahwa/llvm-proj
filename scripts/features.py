#!/usr/bin/env python3
"""
Step 7: Static feature extraction from LLVM IR (.ll).

Extracts per-program IR features including loop depth, arithmetic/memory ratio,
FP density, branch density, GEP/multi-dimensional array indexing density, and kernel family.
Saves results to results/features.csv.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench  # noqa: E402

FEATURES_CSV = bench.RESULTS_DIR / "features.csv"
FEATURE_COLUMNS = [
    "program",
    "family",
    "functions",
    "instruction_count",
    "basic_blocks",
    "branches",
    "loads",
    "stores",
    "calls",
    "arith_ops",
    "fp_ops",
    "mem_ops",
    "geps",
    "multi_dim_geps",
    "loop_count",
    "nested_loops",
    "max_loop_depth",
    "arith_mem_ratio",
    "mem_op_ratio",
    "fp_ratio",
    "gep_density",
    "multi_dim_gep_ratio",
    "nested_loop_ratio",
    "branch_density",
    "call_ratio",
]

ARITH_OP_RE = re.compile(
    r"^\s*(?:%[\w.\-]+\s*=\s*)?"
    r"(?:add|sub|mul|udiv|sdiv|urem|srem|fadd|fsub|fmul|fdiv|frem|shl|lshr|ashr|and|or|xor|icmp|fcmp|fneg)\b"
)
FP_OP_RE = re.compile(r"^\s*(?:%[\w.\-]+\s*=\s*)?(?:fadd|fsub|fmul|fdiv|frem|fcmp|fneg)\b")
BRANCH_RE = re.compile(r"^\s*(?:br|switch|indirectbr)\b")
LOAD_RE = re.compile(r"^\s*(?:%[\w.\-]+\s*=\s*)?load\b")
STORE_RE = re.compile(r"^\s*store\b")
CALL_RE = re.compile(r"^\s*(?:%[\w.\-]+\s*=\s*)?(?:tail\s+|musttail\s+|notail\s+)?call\b")
GEP_RE = re.compile(r"^\s*(?:%[\w.\-]+\s*=\s*)?getelementptr\b")
MULTI_DIM_GEP_RE = re.compile(r"getelementptr\b.*\[\s*\d+\s*x\s*\[\s*\d+\s*x")
LABEL_RE = re.compile(r"^[A-Za-z0-9_.\-$]+:\s*(?:;.*)?$")
FUNC_DEF_RE = re.compile(r"^\s*define\b.*\{")
LOOP_LINE_RE = re.compile(r"^(\s*)Loop at depth (\d+) containing:")


def extract_loop_stats(ll_path: Path, opt_path: str = "opt") -> Tuple[int, int, int]:
    """Run `opt -passes='print<loops>' -disable-output` and return (loop_count, nested_loops, max_depth)."""
    proc = subprocess.run(
        [opt_path, "-passes=print<loops>", str(ll_path), "-disable-output"],
        capture_output=True,
        text=True,
        check=True,
    )
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    loop_count = 0
    nested_loops = 0
    max_depth = 0
    for line in output.splitlines():
        m = LOOP_LINE_RE.match(line)
        if m:
            loop_count += 1
            depth = int(m.group(2))
            if depth >= 2:
                nested_loops += 1
            if depth > max_depth:
                max_depth = depth
    return loop_count, nested_loops, max_depth


def parse_ir_features(ll_text: str) -> Dict[str, int]:
    """Parse LLVM IR text to count instructions, blocks, branches, loads, stores, calls, GEPs, and arithmetic ops."""
    in_function = False
    at_func_start = False
    functions = 0
    basic_blocks = 0
    instruction_count = 0
    branches = 0
    loads = 0
    stores = 0
    calls = 0
    arith_ops = 0
    fp_ops = 0
    geps = 0
    multi_dim_geps = 0

    for raw_line in ll_text.splitlines():
        line = raw_line.split(";", 1)[0].rstrip()
        if not line.strip():
            continue

        if not in_function:
            if FUNC_DEF_RE.match(line):
                in_function = True
                at_func_start = True
                functions += 1
            continue

        if line.strip() == "}":
            in_function = False
            at_func_start = False
            continue

        if LABEL_RE.match(line.strip()):
            basic_blocks += 1
            at_func_start = False
            continue

        if at_func_start:
            basic_blocks += 1
            at_func_start = False

        if raw_line.startswith("  ") or raw_line.startswith("\t"):
            instruction_count += 1
            if BRANCH_RE.match(line):
                branches += 1
            if LOAD_RE.match(line):
                loads += 1
            if STORE_RE.match(line):
                stores += 1
            if CALL_RE.match(line):
                calls += 1
            if ARITH_OP_RE.match(line):
                arith_ops += 1
            if FP_OP_RE.match(line):
                fp_ops += 1
            if GEP_RE.match(line):
                geps += 1
                if MULTI_DIM_GEP_RE.search(line):
                    multi_dim_geps += 1

    return {
        "functions": functions,
        "instruction_count": instruction_count,
        "basic_blocks": basic_blocks,
        "branches": branches,
        "loads": loads,
        "stores": stores,
        "calls": calls,
        "arith_ops": arith_ops,
        "fp_ops": fp_ops,
        "geps": geps,
        "multi_dim_geps": multi_dim_geps,
    }


def extract_features_for_program(
    src_path: Path,
    clang_path: str = "clang",
    opt_path: str = "opt",
) -> Dict[str, object]:
    """Compile a C file to unoptimized IR and extract all static features."""
    with tempfile.TemporaryDirectory(prefix=f"feat_{src_path.stem}_") as tmpdir:
        ll_path = Path(tmpdir) / f"{src_path.stem}.ll"
        bench.compile_to_ir(src_path, ll_path, clang_path=clang_path)
        ll_text = ll_path.read_text(encoding="utf-8", errors="replace")
        counts = parse_ir_features(ll_text)
        loop_count, nested_loops, max_loop_depth = extract_loop_stats(ll_path, opt_path=opt_path)

    mem_ops = counts["loads"] + counts["stores"]
    inst = max(1, counts["instruction_count"])
    arith_mem_ratio = counts["arith_ops"] / max(1, mem_ops)
    mem_op_ratio = mem_ops / inst
    fp_ratio = counts["fp_ops"] / inst
    gep_density = counts["geps"] / inst
    multi_dim_gep_ratio = counts["multi_dim_geps"] / max(1, counts["geps"])
    nested_loop_ratio = nested_loops / max(1, loop_count)
    branch_density = counts["branches"] / inst
    call_ratio = counts["calls"] / inst

    return {
        "program": src_path.stem,
        "family": bench.get_kernel_family(src_path.stem),
        "functions": counts["functions"],
        "instruction_count": counts["instruction_count"],
        "basic_blocks": counts["basic_blocks"],
        "branches": counts["branches"],
        "loads": counts["loads"],
        "stores": counts["stores"],
        "calls": counts["calls"],
        "arith_ops": counts["arith_ops"],
        "fp_ops": counts["fp_ops"],
        "mem_ops": mem_ops,
        "geps": counts["geps"],
        "multi_dim_geps": counts["multi_dim_geps"],
        "loop_count": loop_count,
        "nested_loops": nested_loops,
        "max_loop_depth": max_loop_depth,
        "arith_mem_ratio": round(arith_mem_ratio, 4),
        "mem_op_ratio": round(mem_op_ratio, 4),
        "fp_ratio": round(fp_ratio, 4),
        "gep_density": round(gep_density, 4),
        "multi_dim_gep_ratio": round(multi_dim_gep_ratio, 4),
        "nested_loop_ratio": round(nested_loop_ratio, 4),
        "branch_density": round(branch_density, 4),
        "call_ratio": round(call_ratio, 4),
    }


def write_features_csv(rows: List[Dict[str, object]], csv_path: Path = FEATURES_CSV) -> None:
    """Save extracted features to results/features.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FEATURE_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in FEATURE_COLUMNS})


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract static LLVM IR features for benchmarks")
    parser.add_argument("--program", type=Path, help="Optional single .c file")
    parser.add_argument("--bench-dir", type=Path, default=bench.BENCH_DIR, help="Directory containing .c benchmarks")
    parser.add_argument("--output", type=Path, default=FEATURES_CSV, help="Output CSV path")
    args = parser.parse_args()

    try:
        clang_path, opt_path = bench.check_toolchain()
    except RuntimeError as exc:
        print(f"[TOOLCHAIN ERROR] {exc}", file=sys.stderr)
        return 2

    programs = [args.program] if args.program else bench.discover_benchmarks(args.bench_dir)
    if not programs:
        print("No benchmarks found.", file=sys.stderr)
        return 1

    rows = []
    for src in programs:
        feat = extract_features_for_program(src, clang_path=clang_path, opt_path=opt_path)
        rows.append(feat)
        print(
            f"{feat['program']:15s} ({feat['family']:10s}) | inst={feat['instruction_count']:4d} "
            f"loops={feat['loop_count']:2d}(d={feat['max_loop_depth']}) "
            f"2d_gep={feat['multi_dim_gep_ratio']:.2f} fp={feat['fp_ratio']:.2f} "
            f"arith/mem={feat['arith_mem_ratio']:.2f}"
        )

    write_features_csv(rows, csv_path=args.output)
    print(f"Saved {len(rows)} feature rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
