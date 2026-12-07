# LLVM Pass-Sequence Auto-Tuning — Slide Outline

---
## Slide 1: Title
- **Automated LLVM Pass-Sequence Selection**
- Can static IR features + lightweight ML beat fixed `-O2` / `-O3`?
- Toolchain: `clang`, `opt`, Python, `scikit-learn`, `taskset`

---
## Slide 2: Motivation & Problem
- Compilers ship fixed pass pipelines (`-O1`, `-O2`, `-O3`, `-Os`).
- Different kernels (dense matmul vs branchy string ops vs sorting) benefit from different pass orders and avoid bloat/over-unrolling.
- Goal: Measure headroom via search, then predict good pass sequences from static IR features.

---
## Slide 3: Experimental Pipeline
1. Emit unoptimized IR: `clang -O0 -Xclang -disable-O0-optnone -S -emit-llvm`
2. Transform IR: `opt -passes="..."`
3. Compile & pin to core 2 (`taskset -c 2`), 10-run median
4. Verify checksum against `-O0`

---
## Slide 4: Benchmark Suite (12 Programs)
- **PolyBench:** `gemm`, `jacobi_2d`, `lu`, `atax`, `2mm`, `bicg`, `mvt`
- **Custom:** `mm`, `sort`, `stencil`, `string_ops`, `sieve`
- Each prints a deterministic `CHECKSUM` and runs ~0.5–5s.

---
## Slide 5: Step 6 — Pass Search (Headroom Test)
- Pool of 15 passes (`sroa`, `licm`, `gvn`, `loop-unroll`, `loop-vectorize`, `inline`, etc.)
- 250 random sequences (length 5–12) + greedy pass appending
- Handles `loop-simplify,lcssa` prerequisites and `opt` failures gracefully

---
## Slide 6: Step 7 & 8 — Features & Decision Engine
- **Static Features (`features.py`):** instruction count, BBs, branches, loads/stores, calls, loop count & depth, arith/mem ratio
- **v1 Rules:** loop-heavy -> loop/vec passes; memory-heavy -> `sroa,gvn,licm`; call-heavy -> `inline`
- **v2 ML (LOOCV):** standardized IR features -> kNN / Decision Tree nearest-benchmark sequence

---
## Slide 7: Evaluation & Charts (`scripts/evaluate.py`)
- Insert `results/chart_speedup.png`
- Insert `results/chart_size.png`
- Insert `results/chart_compile_time.png`
- Wins / Ties / Losses table vs `-O2`, `-O3`, and Random Search

---
## Slide 8: Key Takeaways & Stretch Work
- Where search/ML wins vs `-O2` and why `-O3` wins on complex loop nests
- Per-function specialization (`scripts/per_function.py` using `llvm-extract` + `llvm-link`)
- Future: iterative feature extraction after canonicalization (`mem2reg`), larger benchmark corpus
