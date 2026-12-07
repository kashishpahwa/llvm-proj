# LLVM Pass-Sequence Auto-Tuning & Decision Engine — Report

## 1. Objective
Investigate whether custom LLVM `opt` pass sequences selected per program—first via random/greedy search (headroom test) and then predicted from static LLVM IR features—can match or outperform standard compiler optimization levels (`-O2`, `-O3`, `-Os`) on runtime and binary size while preserving exact output correctness.

## 2. Benchmark Suite (`bench/`)
Twelve self-contained C programs calibrated to run ~0.5–5s and verified with deterministic checksums:
- **PolyBench kernels:** `gemm`, `jacobi_2d`, `lu`, `atax`, `2mm`, `bicg`, `mvt`
- **Custom kernels:** `mm` (3-loop matmul), `sort` (hybrid merge/insertion sort), `stencil` (9-point 2D stencil), `string_ops` (pattern search + case transform + FNV-1a), `sieve` (Sieve of Eratosthenes)

## 3. Methodology
1. **IR Compilation & Harness (`scripts/bench.py`):** Compiles C to unoptimized IR via `clang -O0 -Xclang -disable-O0-optnone -S -emit-llvm`, applies `opt -passes=...`, compiles to binary, runs 10 times pinned to CPU core 2 (`taskset -c 2`), takes median runtime, records executable size and compile time, and verifies checksum against `-O0`.
2. **Pass Search (`scripts/search.py`):** Samples 200–500 sequences of length 5–12 from a 15-pass pool (`sroa`, `instcombine`, `simplifycfg`, `gvn`, `licm`, `loop-unroll`, `loop-vectorize`, `slp-vectorizer`, `inline`, `mem2reg`, `early-cse`, `indvars`, `loop-rotate`, `dce`, `reassociate`), automatically inserts `loop-simplify,lcssa` when needed, catches `opt` errors, and applies greedy appending.
3. **Feature Extraction (`scripts/features.py`):** Extracts `instruction_count`, `basic_blocks`, `branches`, `loads`, `stores`, `calls`, `arith_ops`, `mem_ops`, `loop_count`, `max_loop_depth`, `arith_mem_ratio`, `branch_density`, and `call_ratio`.
4. **Decision Engine (`scripts/engine.py`):**
   - **v1 (Heuristic Rules):** Selects loop passes (`loop-rotate,licm,indvars,loop-unroll,loop-vectorize`) when `loop_count >= 4` or `max_loop_depth >= 2`; memory passes (`sroa,early-cse,gvn,licm`) when `arith_mem_ratio < 0.85`; early `inline` when `calls >= 5` or `call_ratio >= 0.03`.
   - **v2 (ML Leave-One-Out CV):** Standardizes IR features and trains a 1-NN (or `DecisionTreeClassifier`) on the other $N-1$ programs to map a held-out benchmark to its nearest neighbor's best pass sequence.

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
