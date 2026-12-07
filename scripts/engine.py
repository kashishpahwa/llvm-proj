#!/usr/bin/env python3
"""
Step 8: Decision engine (v1 rules + v2 Leave-One-Out ML) for LLVM pass selection.

Reads:
  - results/features.csv
  - results/best.csv (for v2 ML training/LOOCV)

Outputs:
  - results/predictions.csv (predicted pass sequences for v1_rules and v2_ml per program)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench  # noqa: E402
import features as feat_mod  # noqa: E402
import search as search_mod  # noqa: E402

PREDICTIONS_CSV = bench.RESULTS_DIR / "predictions.csv"

FEATURE_COLS = [
    "instruction_count",
    "basic_blocks",
    "branches",
    "loads",
    "stores",
    "calls",
    "arith_ops",
    "mem_ops",
    "loop_count",
    "max_loop_depth",
    "arith_mem_ratio",
    "branch_density",
    "call_ratio",
]


def predict_v1_rules(row: Dict[str, float]) -> str:
    """
    Rule-based pass selector (Step 8 v1):
      - loops high -> loop-simplify, lcssa, licm, loop-rotate, indvars, loop-unroll, loop-vectorize
      - memory ratio high -> sroa, gvn, licm
      - calls high -> inline first
      - small/other -> -O1-like pipeline (sroa, instcombine, simplifycfg, early-cse, dce)
    """
    loops = float(row["loop_count"])
    depth = float(row["max_loop_depth"])
    arith_mem_ratio = float(row["arith_mem_ratio"])
    call_ratio = float(row["call_ratio"])
    calls = float(row["calls"])
    inst = float(row["instruction_count"])

    passes: List[str] = ["mem2reg", "sroa"]

    # Calls high -> inline early so downstream passes see larger bodies
    if calls >= 5 or call_ratio >= 0.03:
        passes.insert(0, "inline")

    # Memory heavy (low arith/mem ratio) -> memory scalarization + redundancy elimination
    if arith_mem_ratio < 0.85:
        passes.extend(["sroa", "early-cse", "gvn", "licm"])

    # Loop-heavy kernels -> loop canonicalization + unroll/vectorize
    if loops >= 4 or depth >= 2:
        passes.extend([
            "loop-simplify",
            "lcssa",
            "loop-rotate",
            "licm",
            "indvars",
            "loop-unroll",
            "loop-vectorize",
            "slp-vectorizer",
        ])

    # Small / fallback -> -O1-like cleanup
    if inst < 120 or len(passes) <= 2:
        passes.extend(["instcombine", "simplifycfg", "early-cse", "reassociate", "dce"])
    else:
        passes.extend(["instcombine", "simplifycfg", "dce"])

    # Deduplicate adjacent identical passes while preserving order
    deduped: List[str] = []
    for p in passes:
        if not deduped or deduped[-1] != p:
            deduped.append(p)
    return ",".join(deduped)


def predict_v2_loocv(
    features_df: pd.DataFrame,
    best_df: pd.DataFrame,
    model_type: str = "knn",
) -> pd.DataFrame:
    """
    Leave-One-Out CV ML predictor (Step 8 v2):
    For each benchmark i, train on all benchmarks != i using their IR features -> best_passes,
    then predict the nearest/tree-matched benchmark's best sequence for benchmark i.
    """
    merged = pd.merge(features_df, best_df[["program", "best_passes"]], on="program", how="inner")
    if len(merged) < 2:
        raise ValueError("Need at least 2 programs in both features.csv and best.csv for Leave-One-Out CV.")

    X = merged[FEATURE_COLS].to_numpy(dtype=float)
    programs = merged["program"].tolist()
    best_seqs = merged["best_passes"].tolist()

    preds = []
    for i in range(len(merged)):
        train_idx = [j for j in range(len(merged)) if j != i]
        X_train = X[train_idx]
        train_progs = [programs[j] for j in train_idx]

        X_test = X[i : i + 1]
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        if model_type == "tree":
            clf = DecisionTreeClassifier(max_depth=4, random_state=42)
            clf.fit(X_train_s, train_progs)
            matched_prog = str(clf.predict(X_test_s)[0])
            matched_idx = programs.index(matched_prog)
            pred_passes = best_seqs[matched_idx]
        else:
            # 1-NN in standardized IR feature space -> nearest neighbor benchmark's best sequence
            n_neighbors = 1
            clf = KNeighborsClassifier(n_neighbors=n_neighbors, metric="euclidean")
            clf.fit(X_train_s, train_progs)
            matched_prog = str(clf.predict(X_test_s)[0])
            matched_idx = programs.index(matched_prog)
            pred_passes = best_seqs[matched_idx]

        preds.append(
            {
                "program": programs[i],
                "v2_matched_neighbor": matched_prog,
                "v2_passes": pred_passes,
            }
        )
    return pd.DataFrame(preds)


def main() -> int:
    parser = argparse.ArgumentParser(description="Decision engine v1 (rules) and v2 (ML LOOCV)")
    parser.add_argument("--features", type=Path, default=feat_mod.FEATURES_CSV, help="Path to features.csv")
    parser.add_argument("--best", type=Path, default=search_mod.BEST_CSV, help="Path to best.csv")
    parser.add_argument("--model", choices=["knn", "tree"], default="knn", help="v2 ML model type")
    parser.add_argument("--output", type=Path, default=PREDICTIONS_CSV, help="Output predictions.csv")
    args = parser.parse_args()

    if not args.features.exists():
        print(f"Missing {args.features}. Run `python scripts/features.py` first.", file=sys.stderr)
        return 1

    feat_df = pd.read_csv(args.features)
    feat_df["v1_passes"] = [predict_v1_rules(row) for row in feat_df.to_dict(orient="records")]

    if args.best.exists():
        best_df = pd.read_csv(args.best)
        v2_df = predict_v2_loocv(feat_df, best_df, model_type=args.model)
        out_df = pd.merge(feat_df[["program", "v1_passes"]], v2_df, on="program", how="left")
    else:
        print(f"[warn] {args.best} not found; generating v1 rule predictions only.")
        out_df = feat_df[["program", "v1_passes"]].copy()
        out_df["v2_matched_neighbor"] = ""
        out_df["v2_passes"] = ""

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(out_df[["program", "v1_passes", "v2_matched_neighbor"]].to_string(index=False))
    print(f"\nSaved predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
