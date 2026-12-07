#!/usr/bin/env python3
"""
Step 10 (Stretch): Per-function pass optimization via llvm-extract + llvm-link.

Extracts each defined function from a module's unoptimized IR, chooses a pass sequence
per function based on that function's static IR features, optimizes each function separately,
and relinks all pieces with llvm-link before compiling and timing.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench  # noqa: E402
import engine  # noqa: E402
import features as feat_mod  # noqa: E402

FUNC_NAME_RE = re.compile(r"^\s*define\b.*@([A-Za-z0-9_.\-$]+)\(")


def check_stretch_tools() -> Dict[str, str]:
    """Verify clang, opt, llvm-extract, and llvm-link are available."""
    clang_path, opt_path = bench.check_toolchain()
    extract_path = shutil.which("llvm-extract")
    link_path = shutil.which("llvm-link")
    if not extract_path or not link_path:
        raise RuntimeError(
            "Missing llvm-extract or llvm-link in PATH. Install full llvm toolchain."
        )
    return {
        "clang": clang_path,
        "opt": opt_path,
        "llvm-extract": extract_path,
        "llvm-link": link_path,
    }


def list_defined_functions(ll_text: str) -> List[str]:
    """Return names of functions defined in an LLVM IR module."""
    names: List[str] = []
    for line in ll_text.splitlines():
        m = FUNC_NAME_RE.match(line)
        if m:
            names.append(m.group(1))
    return names


def optimize_per_function(src_path: Path, runs: int = 10, timeout: float = 30.0, cpu_core: int = 2) -> Dict[str, object]:
    """Extract, optimize per function, relink, compile, and benchmark a C file."""
    tools = check_stretch_tools()
    ref_chk, _, _, _ = bench.get_o0_reference(
        src_path, clang_path=tools["clang"], timeout=timeout, cpu_core=cpu_core
    )

    with tempfile.TemporaryDirectory(prefix=f"perfunc_{src_path.stem}_") as tmpdir:
        tmp = Path(tmpdir)
        base_ll = tmp / f"{src_path.stem}.ll"
        bench.compile_to_ir(src_path, base_ll, clang_path=tools["clang"])
        ll_text = base_ll.read_text(encoding="utf-8", errors="replace")
        funcs = list_defined_functions(ll_text)
        if not funcs:
            raise RuntimeError(f"No defined functions found in {src_path}")

        opt_parts: List[Path] = []

        # Extract globals / declarations once by deleting all defined functions from a copy
        globals_ll = tmp / "globals.ll"
        del_cmd = [tools["llvm-extract"]]
        for fn in funcs:
            del_cmd.extend(["-delete", f"-func={fn}"])
        del_cmd.extend(["-S", str(base_ll), "-o", str(globals_ll)])
        subprocess.run(del_cmd, capture_output=True, text=True, check=True)
        opt_parts.append(globals_ll)

        for fn in funcs:
            fn_ll = tmp / f"fn_{fn}.ll"
            fn_opt_ll = tmp / f"fn_{fn}_opt.ll"
            subprocess.run(
                [tools["llvm-extract"], f"-func={fn}", "-S", str(base_ll), "-o", str(fn_ll)],
                capture_output=True,
                text=True,
                check=True,
            )
            fn_text = fn_ll.read_text(encoding="utf-8", errors="replace")
            counts = feat_mod.parse_ir_features(fn_text)
            loop_count, max_depth = feat_mod.extract_loop_stats(fn_ll, opt_path=tools["opt"])
            mem_ops = counts["loads"] + counts["stores"]
            inst = max(1, counts["instruction_count"])
            row = {
                "instruction_count": counts["instruction_count"],
                "basic_blocks": counts["basic_blocks"],
                "branches": counts["branches"],
                "loads": counts["loads"],
                "stores": counts["stores"],
                "calls": counts["calls"],
                "arith_ops": counts["arith_ops"],
                "mem_ops": mem_ops,
                "loop_count": loop_count,
                "max_loop_depth": max_depth,
                "arith_mem_ratio": counts["arith_ops"] / max(1, mem_ops),
                "branch_density": counts["branches"] / inst,
                "call_ratio": counts["calls"] / inst,
            }
            # Apply function-level pipeline per extracted function
            raw_v1 = engine.predict_v1_rules(row)
            if raw_v1.startswith("default<O1>,function(") and raw_v1.endswith(")"):
                inner = raw_v1[len("default<O1>,function("):-1]
                fn_passes = f"mem2reg,sroa,instcombine,simplifycfg,{inner}"
            else:
                fn_passes = ",".join(p for p in raw_v1.split(",") if p != "inline")
            print(f"  func {fn:20s} -> {fn_passes}")
            subprocess.run(
                [tools["opt"], f"-passes={fn_passes}", str(fn_ll), "-S", "-o", str(fn_opt_ll)],
                capture_output=True,
                text=True,
                check=True,
            )
            opt_parts.append(fn_opt_ll)

        linked_ll = tmp / "linked.ll"
        subprocess.run(
            [tools["llvm-link"], "-S", *[str(p) for p in opt_parts], "-o", str(linked_ll)],
            capture_output=True,
            text=True,
            check=True,
        )

        exe_name = f"{src_path.stem}.exe" if os.name == "nt" else src_path.stem
        exe_path = tmp / exe_name
        link_cmd = [tools["clang"], "-O3", "-Xclang", "-disable-llvm-passes"]
        if os.name != "nt":
            link_cmd.append("-march=native")
        else:
            link_cmd.append("-march=native")
        link_cmd.append(str(linked_ll))
        if os.name != "nt":
            link_cmd.append("-lm")
        link_cmd.extend(["-o", str(exe_path)])
        subprocess.run(
            link_cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        median_rt, chk = bench.time_executable(exe_path, runs=runs, timeout=timeout, cpu_core=cpu_core)
        return {
            "program": src_path.stem,
            "passes": "per_function_v1",
            "runtime": round(median_rt, 6),
            "size": exe_path.stat().st_size,
            "correct": bench.checksums_match(chk, ref_chk),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-function LLVM pass optimization via llvm-extract")
    parser.add_argument("--program", type=Path, required=True, help="Path to C benchmark file")
    parser.add_argument("--runs", type=int, default=10, help="Runs for median timing")
    args = parser.parse_args()

    try:
        res = optimize_per_function(args.program, runs=args.runs)
        print(res)
        return 0
    except RuntimeError as exc:
        print(f"[TOOLCHAIN ERROR] {exc}", file=sys.stderr)
        return 2
    except subprocess.SubprocessError as exc:
        print(f"[EXECUTION ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
