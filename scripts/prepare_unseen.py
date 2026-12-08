#!/usr/bin/env python3
"""
Steps 2-3 (Unseen PolyBench): Locate unseen PolyBenchC-4.2.1 kernels automatically,
preprocess each into a standalone single .c file in bench_unseen/, and auto-upgrade
to -DEXTRALARGE_DATASET if -O2 runtime is under 0.05s.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench  # noqa: E402

DEFAULT_UNSEEN_KERNELS = [
    "gemver",
    "gesummv",
    "symm",
    "syr2k",
    "correlation",
    "heat-3d",
    "seidel-2d",
    "floyd-warshall",
    "trisolv",
    "gramschmidt",
    "adi",
    "ludcmp",
]


def find_file(root: Path, filename: str) -> Optional[Path]:
    """Recursively locate a file inside `root`."""
    matches = sorted(root.rglob(filename))
    return matches[0] if matches else None


def preprocess_kernel(
    clang_path: str,
    polybench_c: Path,
    utilities_dir: Path,
    kernel_c: Path,
    out_c: Path,
    dataset_macro: str = "LARGE_DATASET",
) -> None:
    """Preprocess polybench.c + kernel.c into a single standalone C file."""
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False, encoding="utf-8") as wf:
        wf.write('#include "polybench.c"\n')
        wf.write(f'#include "{kernel_c.name}"\n')
        wrapper_path = Path(wf.name)

    try:
        cmd = [
            clang_path,
            "-E",
            "-P",
            f"-D{dataset_macro}",
            "-DPOLYBENCH_DUMP_ARRAYS",
            f"-I{utilities_dir}",
            f"-I{kernel_c.parent}",
            str(wrapper_path),
            "-o",
            str(out_c),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
    finally:
        wrapper_path.unlink(missing_ok=True)


def measure_o2_once(clang_path: str, src_c: Path, timeout: float = 30.0) -> float:
    """Compile `src_c` at -O2 -march=native and measure one execution."""
    with tempfile.TemporaryDirectory(prefix="pb_probe_") as tmpdir:
        exe_path = Path(tmpdir) / (src_c.stem + (".exe" if os.name == "nt" else ""))
        bench.compile_baseline(src_c, "-O2", exe_path, clang_path=clang_path, timeout=60.0)
        start = time.perf_counter()
        subprocess.run([str(exe_path)], capture_output=True, text=True, timeout=timeout, check=True)
        return time.perf_counter() - start


def prepare_unseen(
    pb_dir: Path,
    out_dir: Path,
    kernels: List[str],
    min_runtime: float = 0.05,
) -> List[Path]:
    """Extract and size-check unseen PolyBench kernels into `out_dir`."""
    clang_path, _ = bench.check_toolchain()
    if not pb_dir.exists():
        raise FileNotFoundError(
            f"PolyBench directory not found: {pb_dir}. "
            "Clone it first: git clone https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1.git pb"
        )

    polybench_c = find_file(pb_dir, "polybench.c")
    if polybench_c is None:
        raise FileNotFoundError(f"Could not find polybench.c inside {pb_dir}")
    utilities_dir = polybench_c.parent

    out_dir.mkdir(parents=True, exist_ok=True)
    created: List[Path] = []

    for name in kernels:
        kernel_c = find_file(pb_dir, f"{name}.c")
        if kernel_c is None:
            print(f"  [skip] {name}: {name}.c not found in {pb_dir}", file=sys.stderr)
            continue

        out_c = out_dir / f"{name.replace('-', '_')}.c"
        dataset = "LARGE_DATASET"
        try:
            preprocess_kernel(clang_path, polybench_c, utilities_dir, kernel_c, out_c, dataset_macro=dataset)
            rt = measure_o2_once(clang_path, out_c)
            if rt < min_runtime:
                dataset = "EXTRALARGE_DATASET"
                preprocess_kernel(clang_path, polybench_c, utilities_dir, kernel_c, out_c, dataset_macro=dataset)
                rt = measure_o2_once(clang_path, out_c)
            created.append(out_c)
            print(f"  [ok] {out_c.name:18s} ({dataset:18s}, -O2={rt:.4f}s) <- {kernel_c.relative_to(pb_dir)}")
        except (subprocess.SubprocessError, OSError) as exc:
            print(f"  [skip] {name}: failed to compile/run ({exc})", file=sys.stderr)
            out_c.unlink(missing_ok=True)

    print(f"\nPrepared {len(created)}/{len(kernels)} unseen benchmarks in {out_dir}")
    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract unseen PolyBenchC-4.2.1 kernels into bench_unseen/")
    parser.add_argument("--pb-dir", type=Path, default=bench.ROOT_DIR / "pb", help="Path to cloned PolyBench repo")
    parser.add_argument("--out-dir", type=Path, default=bench.ROOT_DIR / "bench_unseen", help="Output C dir")
    parser.add_argument("--kernels", nargs="+", default=DEFAULT_UNSEEN_KERNELS, help="Kernel names to extract")
    parser.add_argument("--min-runtime", type=float, default=0.05, help="Upgrade to EXTRALARGE_DATASET below this runtime (s)")
    args = parser.parse_args()

    try:
        prepare_unseen(args.pb_dir, args.out_dir, args.kernels, min_runtime=args.min_runtime)
        return 0
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
