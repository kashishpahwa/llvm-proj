# LLVM Pass-Sequence Selection & Auto-Tuning Project

Automated exploration, static feature extraction, and rule/ML-based pass-sequence selection for LLVM (`clang` + `opt`).

## Project Layout

```
.
├── bench/                  # 12 self-contained C benchmarks with deterministic checksums
│   ├── mm.c                # Standard 3-loop matrix multiplication
│   ├── gemm.c              # PolyBench GEMM kernel
│   ├── jacobi_2d.c         # PolyBench 2D 5-point Jacobi stencil
│   ├── lu.c                # PolyBench LU decomposition
│   ├── atax.c              # PolyBench ATAX kernel
│   ├── 2mm.c               # PolyBench 2MM kernel
│   ├── bicg.c              # PolyBench BiCG kernel
│   ├── mvt.c               # PolyBench MVT kernel
│   ├── sort.c              # Hybrid merge/insertion sort
│   ├── stencil.c           # 2D 9-point convolution stencil
│   ├── string_ops.c        # Pattern count, case transform, FNV-1a hash
│   └── sieve.c             # Sieve of Eratosthenes + prime gap checksum
├── scripts/
│   ├── bench.py            # Step 2, 4, 5: compile/opt harness & baseline runner
│   ├── search.py           # Step 6: random + greedy pass search
│   ├── features.py         # Step 7: LLVM IR static feature extractor
│   ├── engine.py           # Step 8: v1 rule-based & v2 ML (LOOCV) decision engine
│   ├── evaluate.py         # Step 9: evaluation tables, W/T/L counts, matplotlib charts
│   └── per_function.py     # Step 10 (stretch): per-function llvm-extract + llvm-link
├── results/                # Generated CSVs and bar charts
├── requirements.txt
├── REPORT.md
└── SLIDES.md
```

## Environment Setup

### Option A: Windows Only (No WSL / No Ubuntu)
> **Note:** The standard official Windows LLVM installer (`winget install LLVM.LLVM`) includes `clang.exe` but **omits `opt.exe`**. Use **MSYS2** or **Scoop** on Windows so you get both `clang.exe` and `opt.exe`:

1. **Install MSYS2** (from PowerShell):
   ```powershell
   winget install MSYS2.MSYS2
   ```
   Open **MSYS2 CLANG64** from the Start Menu and install LLVM + Clang:
   ```bash
   pacman -S --needed mingw-w64-clang-x86_64-clang mingw-w64-clang-x86_64-llvm
   ```
   Add `C:\msys64\clang64\bin` to your Windows `PATH` (or run in PowerShell for the session: `$env:PATH = "C:\msys64\clang64\bin;" + $env:PATH`), then check:
   ```powershell
   clang --version
   opt --version
   ```
   *(Alternative: with Scoop, `scoop install main/llvm` provides both `clang` and `opt`.)*
2. **Activate the Windows Python virtual environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

### Option B: WSL2 Ubuntu
> **Important:** Keep and run the project inside the WSL2 Linux filesystem (`~/llvm-proj`), not `/mnt/c/...`, for fast disk I/O and low-noise timings.

1. **Install WSL2 (PowerShell as Administrator, then reboot):**
   ```powershell
   wsl --install -d Ubuntu
   ```
2. **Install system toolchain inside Ubuntu:**
   ```bash
   sudo apt update
   sudo apt install -y clang llvm build-essential python3-pip python3-venv hyperfine linux-tools-generic
   clang --version
   opt --version
   ```
   If `opt` is not found, locate it via `ls /usr/lib/llvm-*/bin/` and add it to `PATH` in `~/.bashrc`:
   ```bash
   export PATH=/usr/lib/llvm-18/bin:$PATH
   ```
3. **Create & activate Python virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   *(On Windows PowerShell, the local venv created here is `.venv\Scripts\Activate.ps1`.)*

## Reproduce Steps

### Step 2: Single-file pipeline check
```bash
clang -O2 -Xclang -disable-llvm-passes -march=native -S -emit-llvm bench/mm.c -o mm.ll
opt -passes="default<O1>,function(loop-simplify,lcssa,loop-interchange,loop-mssa(licm),loop-unroll,loop-vectorize)" mm.ll -o mm_opt.bc
clang -O3 -march=native -Xclang -disable-llvm-passes mm_opt.bc -lm -o mm_opt
./mm_opt
python scripts/bench.py --program bench/mm.c --print-o2-pipeline
```

### Step 4 & 5: Single pass-list test & baselines (`-O0`, `-O1`, `-O2`, `-O3`, `-Os`)
```bash
python scripts/bench.py --program bench/mm.c --passes "default<O1>,function(loop-simplify,lcssa,loop-interchange,loop-vectorize)"
python scripts/bench.py --baselines
```

### Step 6: `-O2` seeded + random/greedy pass search (with interleaved `-O2` gate)
```bash
python scripts/search.py --trials 40 --greedy-steps 3
# Or pivot to .text code size:
# python scripts/search.py --trials 40 --target size
```

### Step 7: Static IR feature extraction
```bash
python scripts/features.py
```

### Step 8: Decision engine (`v1` `-O2`+rules + `v2` Leave-One-Family-Out ML)
```bash
python scripts/engine.py --model knn
# Or decision tree:
# python scripts/engine.py --model tree
```

### Step 9: Interleaved 15-run validation, per-family evaluation & charts
```bash
python scripts/validate.py --runs 15
python scripts/evaluate.py --win-tol 0.05
```
Outputs `results/validated.csv`, `results/eval_summary.csv`, `results/eval_by_family.csv`, and charts `results/chart_family_speedup.png`, `results/chart_speedup.png`, `results/chart_size.png`, and `results/chart_compile_time.png`.

### Step 10 (Stretch): Per-function optimization
```bash
python scripts/per_function.py --program bench/string_ops.c
```
