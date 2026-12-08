# LLVM Pass-Sequence Auto-Tuning & Decision Engine — Report

## 1. Objective
Investigate whether custom LLVM `opt` pass sequences selected per program—first via random/greedy search (headroom test) and then predicted from static LLVM IR features—can match or outperform standard compiler optimization levels (`-O2`, `-O3`, `-Os`) on runtime and binary size while preserving exact output correctness.

## 2. Benchmark Suite (`bench/`)
38 self-contained C programs across **19 kernel families** (size and loop-order variants) verified with deterministic checksums:
- **PolyBench / Linear Algebra & Stencils:** `2mm`, `3mm`, `atax`, `bicg`, `cholesky`, `covariance`, `doitgen`, `fdtd_2d`, `gemm`, `jacobi_2d`, `lu`, `mvt`, `syrk`, `trmm`
- **Custom Kernels:** `mm` (`i-j-k`, `i-k-j`, `256`), `sort`, `stencil`, `string_ops`, `sieve`

## 3. Methodology
1. **IR Compilation & Backend Codegen (`scripts/bench.py`):** Emits metadata-rich IR via `clang -O2 -Xclang -disable-llvm-passes -march=native -S -emit-llvm`, runs `opt -passes=...`, compiles bitcode with `clang -O3 -Xclang -disable-llvm-passes -march=native`, measures `.text` section size (`size`), and checks checksums against `-O0`.
2. **`-O2`-Seeded Pass Search (`scripts/search.py`):** Starts from the expanded `-O2` pipeline (`opt -O2 -print-pipeline-passes`) and tests targeted loop-transformation strategies (`loop-interchange`, `loop-unroll-and-jam`, `loop-fusion`, `loop-distribute`, `loop-load-elim`) plus mutations. A 15-run interleaved confirmation gate keeps a candidate only if it beats `-O2` by `>2%`, eliminating winner's-curse regressions.
3. **Static Features (`scripts/features.py`):** Extracts instruction counts, loop count/depth, nested loop ratio, arithmetic/memory ratio, FP op ratio, multi-dimensional GEP ratio, branch density, and kernel family.
4. **Decision Engine (`scripts/engine.py`):**
   - **v1 (`-O2` + Rules):** Anchored on `-O2`; injects `loop-interchange` for deep 3D multi-dim FP nests and `loop-fusion` for 2D stencil/multi-loop FP nests, leaving other kernels at `-O2`.
   - **v2 (ML Leave-One-Family-Out):** Holds out the entire kernel family (`family != held_out_family`) so size variants never leak across train/test, predicting the best optimization strategy via standardized kNN or Decision Tree.
5. **Interleaved Validation & Evaluation (`scripts/validate.py`, `scripts/evaluate.py`):** Re-times `-O2`, `-O3`, search, `v1`, and `v2` interleaved across 15 rounds (median ± half-IQR spread), uses a `±5%` tie band, and aggregates geomean speedup per kernel family.

## 4. Results Summary
*(Run the pipeline inside WSL2 Ubuntu using `README.md`, then paste the output of `python scripts/evaluate.py` and attach `results/chart_speedup.png`, `results/chart_size.png`, and `results/chart_compile_time.png`.)*

| Metric | `-O2` | `-O3` | Random+Greedy Search | Engine v1 (Rules) | Engine v2 (ML LOOCV) |
|---|---:|---:|---:|---:|---:|
| Wins vs `-O2` | — | TBD | TBD | TBD | TBD |
| Ties vs `-O2` | — | TBD | TBD | TBD | TBD |
| Losses vs `-O2` | — | TBD | TBD | TBD | TBD |

## 5. Discussion of Losses & Limitations
- Fixed `-O2`/`-O3` pipelines run carefully tuned multi-stage pass repetitions (e.g., repeated `instcombine` + `simplifycfg` cleanup between loop/vectorization stages) and target-specific cost models, whereas short random sequences may omit canonicalization prerequisites.
- Leave-One-Out evaluation on 12 programs means sparse coverage for outlier kernels like `sieve` or `string_ops` compared to dense linear-algebra PolyBench kernels.
- Stretch exploration (`scripts/per_function.py`) demonstrates per-function specialization via `llvm-extract` + `llvm-link` when mixed cold/hot functions exist in one translation unit.
