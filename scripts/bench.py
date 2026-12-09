#!/usr/bin/env python3
"""
Benchmark harness for LLVM pass-sequence evaluation (Steps 2, 4, and 5).

Usage examples:
  python scripts/bench.py --program bench/mm.c --passes "sroa,licm,loop-unroll"
  python scripts/bench.py --baselines
  python scripts/bench.py --program bench/mm.c --print-o2-pipeline
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT_DIR / "bench"
RESULTS_DIR = ROOT_DIR / "results"
RUNS_CSV = RESULTS_DIR / "runs.csv"
CSV_COLUMNS = ["program", "passes", "runtime", "size", "compile_time", "correct"]

BASELINES = ["-O0", "-O1", "-O2", "-O3", "-Os"]


def check_toolchain() -> Tuple[str, str]:
    """Verify clang and opt exist in PATH and return their paths."""
    clang_path = shutil.which("clang")
    opt_path = shutil.which("opt")
    if not clang_path or not opt_path:
        missing = [name for name, p in [("clang", clang_path), ("opt", opt_path)] if not p]
        raise RuntimeError(
            f"Missing required LLVM tools in PATH: {', '.join(missing)}. "
            "Install clang and llvm (in WSL/Ubuntu: sudo apt install -y clang llvm) "
            "and ensure opt is on PATH."
        )
    return clang_path, opt_path


def discover_benchmarks(bench_dir: Path = BENCH_DIR) -> List[Path]:
    """Return sorted list of .c benchmark files."""
    if not bench_dir.exists():
        return []
    return sorted(bench_dir.glob("*.c"))


FAMILY_MAP: Dict[str, str] = {
    "2mm": "2mm",
    "2mm_200": "2mm",
    "3mm": "3mm",
    "3mm_col": "3mm",
    "atax": "atax",
    "atax_800": "atax",
    "bicg": "bicg",
    "bicg_800": "bicg",
    "cholesky": "cholesky",
    "cholesky_col": "cholesky",
    "covariance": "covariance",
    "covariance_col": "covariance",
    "doitgen": "doitgen",
    "doitgen_col": "doitgen",
    "fdtd_2d": "fdtd_2d",
    "fdtd_2d_fused": "fdtd_2d",
    "gemm": "gemm",
    "gemm_256": "gemm",
    "jacobi_2d": "jacobi_2d",
    "jacobi_512": "jacobi_2d",
    "lu": "lu",
    "lu_256": "lu",
    "mm": "mm",
    "mm_256": "mm",
    "mm_ikj": "mm",
    "mvt": "mvt",
    "mvt_800": "mvt",
    "mvt_row": "mvt",
    "sieve": "sieve",
    "sort": "sort",
    "sort_40k": "sort",
    "stencil": "stencil",
    "stencil_256": "stencil",
    "string_ops": "string_ops",
    "syrk": "syrk",
    "syrk_col": "syrk",
    "trmm": "trmm",
    "trmm_col": "trmm",
}


def get_kernel_family(program_name: str) -> str:
    """Map a benchmark stem to its kernel family for Leave-One-Family-Out evaluation."""
    if program_name in FAMILY_MAP:
        return FAMILY_MAP[program_name]
    return program_name.split("_")[0]


def get_text_size(exe_path: Path) -> int:
    """
    Return the .text section size (bytes) using `size` (or `llvm-size`), falling back
    to file byte size when section tools are unavailable.
    """
    size_bin = shutil.which("llvm-size") or shutil.which("size")
    if size_bin:
        try:
            proc = subprocess.run(
                [size_bin, str(exe_path)],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=True,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if len(lines) >= 2:
                parts = lines[1].split()
                if parts and parts[0].isdigit():
                    return int(parts[0])
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
    return os.path.getsize(exe_path)


def parse_checksum(output: str) -> str:
    """
    Extract CHECKSUM token from program output if present; otherwise return a
    deterministic SHA-256 digest of stdout+stderr (for PolyBench DUMP_ARRAYS).
    """
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("CHECKSUM:"):
            return stripped.split(":", 1)[1].strip()
    cleaned = output.strip()
    if not cleaned:
        return ""
    return "sha256:" + hashlib.sha256(cleaned.encode("utf-8", errors="replace")).hexdigest()


def checksums_match(observed: str, expected: str, rel_tol: float = 1e-5, abs_tol: float = 1e-6) -> bool:
    """Compare observed checksum/digest against reference (exact match for digests/ints, float-tolerant for scalar CHECKSUM)."""
    if not observed or not expected:
        return False
    if observed == expected:
        return True
    if observed.startswith("sha256:") or expected.startswith("sha256:"):
        return False
    try:
        obs_val = float(observed)
        exp_val = float(expected)
        return math.isclose(obs_val, exp_val, rel_tol=rel_tol, abs_tol=abs_tol)
    except ValueError:
        return False


def _combine_output(stdout: str, stderr: str) -> str:
    """Combine stdout and stderr into one deterministic output string."""
    if stdout and stderr:
        return stdout + "\n" + stderr
    return stdout or stderr or ""


def _run_pinned(cmd: List[str], timeout: float, cpu_core: int = 2) -> Tuple[float, str]:
    """Execute a binary pinned to a CPU core (taskset on Linux, affinity mask on Windows), capturing stdout+stderr."""
    run_cmd = list(cmd)
    n_cpus = os.cpu_count() or 1
    safe_core = max(0, min(cpu_core, n_cpus - 1))
    if platform.system() == "Linux" and shutil.which("taskset"):
        run_cmd = ["taskset", "-c", str(safe_core)] + run_cmd
        start = time.perf_counter()
        proc = subprocess.run(
            run_cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
        return time.perf_counter() - start, _combine_output(proc.stdout, proc.stderr)

    if platform.system() == "Windows":
        start = time.perf_counter()
        proc = subprocess.Popen(
            run_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            # Pin process to 1 << safe_core via Win32 SetProcessAffinityMask
            mask = 1 << safe_core
            ctypes.windll.kernel32.SetProcessAffinityMask(int(proc._handle), ctypes.c_size_t(mask))
        except Exception:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
        elapsed = time.perf_counter() - start
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, run_cmd, output=stdout, stderr=stderr)
        return elapsed, _combine_output(stdout, stderr)

    start = time.perf_counter()
    proc = subprocess.run(
        run_cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return time.perf_counter() - start, _combine_output(proc.stdout, proc.stderr)


def compile_to_ir(
    src_path: Path,
    ll_path: Path,
    clang_path: str = "clang",
    timeout: float = 60.0,
    march_native: bool = True,
) -> float:
    """
    Compile C source to unoptimized LLVM IR while preserving TBAA metadata and inline attributes.
    Uses -O2 -Xclang -disable-llvm-passes so custom passes start from the same IR as -O2/-O3.
    """
    cmd = [clang_path, "-O2", "-Xclang", "-disable-llvm-passes"]
    if march_native:
        cmd.append("-march=native")
    cmd.extend(["-S", "-emit-llvm", str(src_path), "-o", str(ll_path)])
    start = time.perf_counter()
    subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    return time.perf_counter() - start


def compile_baseline(
    src_path: Path,
    opt_flag: str,
    exe_path: Path,
    clang_path: str = "clang",
    timeout: float = 60.0,
    march_native: bool = True,
) -> float:
    """Compile C source directly with a standard optimization flag (-O0..-Os)."""
    cmd = [clang_path, opt_flag]
    if march_native:
        cmd.append("-march=native")
    cmd.append(str(src_path))
    if os.name != "nt":
        cmd.append("-lm")
    cmd.extend(["-o", str(exe_path)])
    start = time.perf_counter()
    subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
    return time.perf_counter() - start


def run_opt_and_compile(
    ll_path: Path,
    passes: str,
    opt_bc_path: Path,
    exe_path: Path,
    clang_path: str = "clang",
    opt_path: str = "opt",
    timeout: float = 60.0,
    march_native: bool = True,
) -> float:
    """
    Run opt -passes=<passes> on IR to emit bitcode, then run -O3 backend codegen
    with -Xclang -disable-llvm-passes so backend quality matches -O3.
    """
    opt_cmd = [opt_path, f"-passes={passes}", str(ll_path), "-o", str(opt_bc_path)]
    clang_cmd = [clang_path, "-O3", "-Xclang", "-disable-llvm-passes"]
    if march_native:
        clang_cmd.append("-march=native")
    clang_cmd.append(str(opt_bc_path))
    if os.name != "nt":
        clang_cmd.append("-lm")
    clang_cmd.extend(["-o", str(exe_path)])

    start = time.perf_counter()
    subprocess.run(opt_cmd, capture_output=True, text=True, timeout=timeout, check=True)
    subprocess.run(clang_cmd, capture_output=True, text=True, timeout=timeout, check=True)
    return time.perf_counter() - start


def get_o2_pipeline_string(ll_path: Path, opt_path: str = "opt", timeout: float = 30.0) -> str:
    """Return the exact pass pipeline string used by `opt -O2` on `ll_path`."""
    proc = subprocess.run(
        [opt_path, "-O2", "-print-pipeline-passes", str(ll_path), "-disable-output"],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return (proc.stdout.strip() or proc.stderr.strip())


def time_executable(
    exe_path: Path,
    runs: int = 10,
    timeout: float = 30.0,
    cpu_core: int = 2,
) -> Tuple[float, str]:
    """Run executable `runs` times and return (median_runtime_s, checksum)."""
    timings: List[float] = []
    checksum = ""
    for _ in range(runs):
        elapsed, stdout = _run_pinned([str(exe_path)], timeout=timeout, cpu_core=cpu_core)
        timings.append(elapsed)
        checksum = parse_checksum(stdout)
    return statistics.median(timings), checksum


def time_interleaved(
    configs: Dict[str, Path],
    runs: int = 15,
    timeout: float = 30.0,
    cpu_core: int = 2,
    seed: int = 42,
) -> Dict[str, Tuple[float, float, str]]:
    """
    Run all executables in `configs` interleaved across `runs` rounds (shuffled each round)
    to reduce VM drift/noise. Returns {label: (median_s, half_iqr_s, checksum)}.
    """
    rng = random.Random(seed)
    labels = list(configs.keys())
    samples: Dict[str, List[float]] = {k: [] for k in labels}
    checksums: Dict[str, str] = {k: "" for k in labels}

    # Warm-up pass (discarded) to stabilize instruction cache / frequency scaling
    for lbl in labels:
        _run_pinned([str(configs[lbl])], timeout=timeout, cpu_core=cpu_core)

    for _ in range(runs):
        order = list(labels)
        rng.shuffle(order)
        for lbl in order:
            elapsed, stdout = _run_pinned([str(configs[lbl])], timeout=timeout, cpu_core=cpu_core)
            samples[lbl].append(elapsed)
            checksums[lbl] = parse_checksum(stdout)

    out: Dict[str, Tuple[float, float, str]] = {}
    for lbl in labels:
        vals = sorted(samples[lbl])
        med = statistics.median(vals)
        if len(vals) >= 4:
            q1 = vals[len(vals) // 4]
            q3 = vals[(3 * len(vals)) // 4]
            spread = 0.5 * (q3 - q1)
        else:
            spread = 0.0
        out[lbl] = (med, spread, checksums[lbl])
    return out


def build_executable(
    src_path: Path,
    passes_or_flag: str,
    exe_path: Path,
    ll_path: Optional[Path] = None,
    clang_path: str = "clang",
    opt_path: str = "opt",
    timeout: float = 60.0,
) -> float:
    """Compile either a baseline flag or an opt pass pipeline to `exe_path`, returning compile_time."""
    if passes_or_flag in BASELINES:
        return compile_baseline(src_path, passes_or_flag, exe_path, clang_path=clang_path, timeout=timeout)

    with tempfile.TemporaryDirectory(prefix="llvm_build_") as tmpdir:
        tmp = Path(tmpdir)
        ir_compile_time = 0.0
        if ll_path is None:
            ll_path = tmp / f"{src_path.stem}.ll"
            ir_compile_time = compile_to_ir(src_path, ll_path, clang_path=clang_path, timeout=timeout)
        opt_bc_path = tmp / f"{src_path.stem}_opt.bc"
        opt_compile_time = run_opt_and_compile(
            ll_path,
            passes_or_flag,
            opt_bc_path,
            exe_path,
            clang_path=clang_path,
            opt_path=opt_path,
            timeout=timeout,
        )
        return ir_compile_time + opt_compile_time


def get_reference(
    src_path: Path,
    opt_flag: str = "-O0",
    clang_path: str = "clang",
    timeout: float = 30.0,
    cpu_core: int = 2,
) -> Tuple[str, float, int, float]:
    """Compile and run reference binary (`-O0` or `-O2`) once to obtain (digest, runtime, size, compile_time)."""
    with tempfile.TemporaryDirectory(prefix="llvm_ref_") as tmpdir:
        exe_path = Path(tmpdir) / (src_path.stem + ("_ref.exe" if os.name == "nt" else "_ref"))
        compile_time = compile_baseline(src_path, opt_flag, exe_path, clang_path=clang_path, timeout=timeout)
        size = get_text_size(exe_path)
        runtime, output = _run_pinned([str(exe_path)], timeout=timeout, cpu_core=cpu_core)
        return parse_checksum(output), runtime, size, compile_time


def get_o0_reference(
    src_path: Path,
    clang_path: str = "clang",
    timeout: float = 30.0,
    cpu_core: int = 2,
) -> Tuple[str, float, int, float]:
    """Compile and run -O0 reference once to obtain (checksum, runtime, size, compile_time)."""
    return get_reference(src_path, opt_flag="-O0", clang_path=clang_path, timeout=timeout, cpu_core=cpu_core)


def benchmark_config(
    src_path: Path,
    passes_or_flag: str,
    ref_checksum: str,
    runs: int = 10,
    timeout: float = 30.0,
    cpu_core: int = 2,
    ll_path: Optional[Path] = None,
    clang_path: str = "clang",
    opt_path: str = "opt",
) -> Dict[str, object]:
    """
    Evaluate either a baseline flag (e.g. '-O2') or an opt pass list (e.g. 'sroa,licm')
    on `src_path`, returning a dict matching CSV_COLUMNS.
    """
    prog_name = src_path.stem
    with tempfile.TemporaryDirectory(prefix="llvm_bench_") as tmpdir:
        tmp = Path(tmpdir)
        exe_name = f"{prog_name}.exe" if os.name == "nt" else prog_name
        exe_path = tmp / exe_name
        compile_time = build_executable(
            src_path=src_path,
            passes_or_flag=passes_or_flag,
            exe_path=exe_path,
            ll_path=ll_path,
            clang_path=clang_path,
            opt_path=opt_path,
            timeout=max(60.0, timeout),
        )
        size = get_text_size(exe_path)
        median_rt, checksum = time_executable(exe_path, runs=runs, timeout=timeout, cpu_core=cpu_core)
        correct = checksums_match(checksum, ref_checksum)

    return {
        "program": prog_name,
        "passes": passes_or_flag,
        "runtime": round(median_rt, 6),
        "size": size,
        "compile_time": round(compile_time, 6),
        "correct": bool(correct),
    }


def append_run_row(row: Dict[str, object], csv_path: Path = RUNS_CSV) -> None:
    """Append a single benchmark result row to CSV, writing header if needed."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in CSV_COLUMNS})


def run_baselines(
    programs: List[Path],
    runs: int = 10,
    timeout: float = 30.0,
    cpu_core: int = 2,
    csv_path: Path = RUNS_CSV,
    flags: Optional[List[str]] = None,
    ref_flag: str = "-O0",
) -> List[Dict[str, object]]:
    """Run baseline optimization flags across all benchmark programs (Step 5)."""
    clang_path, opt_path = check_toolchain()
    results: List[Dict[str, object]] = []
    use_flags = flags or BASELINES

    for src_path in programs:
        print(f"[baseline] Computing {ref_flag} reference for {src_path.name}...")
        ref_checksum, _, _, _ = get_reference(
            src_path, opt_flag=ref_flag, clang_path=clang_path, timeout=timeout, cpu_core=cpu_core
        )

        for flag in use_flags:
            try:
                row = benchmark_config(
                    src_path=src_path,
                    passes_or_flag=flag,
                    ref_checksum=ref_checksum,
                    runs=runs,
                    timeout=timeout,
                    cpu_core=cpu_core,
                    clang_path=clang_path,
                    opt_path=opt_path,
                )
                append_run_row(row, csv_path=csv_path)
                results.append(row)
                print(
                    f"  {row['program']:15s} {flag:4s} -> "
                    f"rt={row['runtime']:.4f}s size={row['size']}B "
                    f"ct={row['compile_time']:.3f}s ok={row['correct']}"
                )
            except (subprocess.SubprocessError, OSError) as exc:
                print(f"  [ERROR] {src_path.stem} {flag}: {exc}", file=sys.stderr)
    return results


def print_o2_pipeline(src_path: Path) -> None:
    """Print the passes run by opt -O2 on a given C program (Step 2)."""
    clang_path, opt_path = check_toolchain()
    with tempfile.TemporaryDirectory(prefix="llvm_pipe_") as tmpdir:
        ll_path = Path(tmpdir) / f"{src_path.stem}.ll"
        compile_to_ir(src_path, ll_path, clang_path=clang_path)
        print(get_o2_pipeline_string(ll_path, opt_path=opt_path))


def normalize_opt_flag(flag: str) -> str:
    """Normalize 'O2' or '-O2' to '-O2' so CLI flags starting with '-' never confuse argparse."""
    f = flag.strip()
    if f and not f.startswith("-") and f.startswith("O"):
        return f"-{f}"
    return f


def main() -> int:
    parser = argparse.ArgumentParser(description="LLVM pass-sequence benchmark harness")
    parser.add_argument("--program", type=Path, help="Path to C benchmark file (e.g. bench/mm.c)")
    parser.add_argument("--bench-dir", type=Path, default=BENCH_DIR, help="Directory containing .c benchmarks")
    parser.add_argument("--passes", type=str, help="Comma-separated opt pass list or baseline flag (-O2)")
    parser.add_argument("--baselines", action="store_true", help="Run baseline flags on all benchmarks in --bench-dir")
    parser.add_argument(
        "--flags",
        type=str,
        default=",".join(BASELINES),
        help="Comma-separated baseline flags (e.g. O2,O3 or -O2,-O3)",
    )
    parser.add_argument("--ref-flag", type=str, default="O0", help="Reference flag for output check (O0 or O2)")
    parser.add_argument("--print-o2-pipeline", action="store_true", help="Print opt -O2 pass pipeline for --program")
    parser.add_argument("--runs", type=int, default=10, help="Number of executions per median (default: 10)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Timeout per run in seconds (default: 30)")
    parser.add_argument("--cpu", type=int, default=2, help="CPU core for taskset pinning (default: 2)")
    parser.add_argument("--output", type=Path, default=RUNS_CSV, help="Output CSV path (default: results/runs.csv)")
    args = parser.parse_args()

    try:
        if args.print_o2_pipeline:
            if not args.program:
                parser.error("--print-o2-pipeline requires --program")
            print_o2_pipeline(args.program)
            return 0

        ref_flag = normalize_opt_flag(args.ref_flag)
        if args.baselines:
            programs = discover_benchmarks(args.bench_dir)
            if not programs:
                print(f"No .c files found in {args.bench_dir}", file=sys.stderr)
                return 1
            parsed_flags = [normalize_opt_flag(x) for x in args.flags.split(",") if x.strip()]
            run_baselines(
                programs,
                runs=args.runs,
                timeout=args.timeout,
                cpu_core=args.cpu,
                csv_path=args.output,
                flags=parsed_flags,
                ref_flag=ref_flag,
            )
            return 0

        if not args.program or not args.passes:
            parser.error("Provide either --baselines or both --program and --passes")

        clang_path, opt_path = check_toolchain()
        ref_checksum, _, _, _ = get_reference(
            args.program, opt_flag=ref_flag, clang_path=clang_path, timeout=args.timeout, cpu_core=args.cpu
        )
        row = benchmark_config(
            src_path=args.program,
            passes_or_flag=args.passes,
            ref_checksum=ref_checksum,
            runs=args.runs,
            timeout=args.timeout,
            cpu_core=args.cpu,
            clang_path=clang_path,
            opt_path=opt_path,
        )
        append_run_row(row, csv_path=args.output)
        print(row)
        return 0
    except RuntimeError as exc:
        print(f"[TOOLCHAIN ERROR] {exc}", file=sys.stderr)
        return 2
    except subprocess.SubprocessError as exc:
        print(f"[EXECUTION ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
