#!/usr/bin/env python3
"""
Step 8: Decision engine (v1 rules on -O2 base + v2 Leave-One-Family-Out ML).

Reads:
  - results/features.csv
  - results/best.csv (for v2 ML Leave-One-Family-Out training)

Outputs:
  - results/predictions.csv (predicted strategies and pass pipelines for v1 and v2)
"""

from __future__ import annotations

import argparse
import sys
import tempfile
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


def predict_v1_strategy(row: Dict[str, float]) -> str:
    """
    Rule-based strategy selector (Step 8 v1) anchored on the -O2 base pipeline:
      - Deep 3D FP multi-dim array nests -> inject loop-interchange before vectorize
      - 2D FP stencil/multi-loop nests (low call ratio, high multi-dim GEPs) -> inject loop-fusion
      - Everything else (sort, sieve, string_ops, flat loops) -> pure -O2 base (no regression)
    """
    depth = float(row.get("max_loop_depth", 0))
    nested = float(row.get("nested_loops", 0))
    fp_ratio = float(row.get("fp_ratio", 0))
    multi_dim_ratio = float(row.get("multi_dim_gep_ratio", 0))
    branch_density = float(row.get("branch_density", 0))

    if fp_ratio >= 0.02 and multi_dim_ratio >= 0.15:
        if depth >= 3:
            return "o2_interchange"
        if depth == 2 and nested >= 2 and branch_density < 0.14:
            return "o2_fusion"
    return "o2_base"


def predict_v1_rules(row: Dict[str, float], o2_pipeline: str = "default<O2>") -> str:
    """Return concrete pass pipeline for v1 rules on `o2_pipeline`."""
    strat = predict_v1_strategy(row)
    if o2_pipeline == "default<O2>":
        if strat == "o2_base":
            return "default<O2>"
        if strat == "o2_interchange":
            return "default<O2>,function(loop-simplify,lcssa,loop-interchange)"
        if strat == "o2_fusion":
            return "default<O2>,function(loop-simplify,lcssa,loop-fusion)"
    return search_mod.apply_strategy(o2_pipeline, strat)


def _get_program_o2_pipelines(programs: List[str], bench_dir: Path = bench.BENCH_DIR) -> Dict[str, str]:
    """Obtain expanded `opt -O2` pipeline strings per program when clang/opt are available."""
    pipelines: Dict[str, str] = {p: "default<O2>" for p in programs}
    try:
        clang_path, opt_path = bench.check_toolchain()
    except RuntimeError:
        return pipelines

    with tempfile.TemporaryDirectory(prefix="eng_o2_") as tmpdir:
        tmp = Path(tmpdir)
        for prog in programs:
            src_path = bench_dir / f"{prog}.c"
            if not src_path.exists():
                continue
            ll_path = tmp / f"{prog}.ll"
            try:
                bench.compile_to_ir(src_path, ll_path, clang_path=clang_path)
                pipelines[prog] = bench.get_o2_pipeline_string(ll_path, opt_path=opt_path)
            except Exception:
                pass
    return pipelines


def _fit_and_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_progs: List[str],
    X_test: np.ndarray,
    model_type: str = "knn",
) -> tuple[str, str]:
    """Fit scaler + classifier on train split and predict (strategy, nearest_neighbor) for 1 test row."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    unique_classes = set(y_train.tolist())
    if len(unique_classes) == 1:
        pred_strategy = str(next(iter(unique_classes)))
        dists = np.linalg.norm(X_train_s - X_test_s, axis=1)
        nearest_prog = train_progs[int(np.argmin(dists))]
        return pred_strategy, nearest_prog

    if model_type == "tree":
        clf = DecisionTreeClassifier(max_depth=4, min_samples_leaf=2, random_state=42)
        clf.fit(X_train_s, y_train)
        pred_strategy = str(clf.predict(X_test_s)[0])
    else:
        k = min(3, len(train_progs))
        clf = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean")
        clf.fit(X_train_s, y_train)
        pred_strategy = str(clf.predict(X_test_s)[0])

    dists = np.linalg.norm(X_train_s - X_test_s, axis=1)
    nearest_prog = train_progs[int(np.argmin(dists))]
    return pred_strategy, nearest_prog


def predict_v2_out_of_sample(
    train_features_df: pd.DataFrame,
    train_best_df: pd.DataFrame,
    test_features_df: pd.DataFrame,
    model_type: str = "knn",
) -> pd.DataFrame:
    """Train v2 strictly on `train_*` (e.g. old 38 programs) and predict on unseen `test_features_df`."""
    strategy_col = "best_strategy" if "best_strategy" in train_best_df.columns else "best_passes"
    train_merged = pd.merge(
        train_features_df,
        train_best_df[["program", strategy_col]].rename(columns={strategy_col: "target_label"}),
        on="program",
        how="inner",
    )
    if len(train_merged) < 2:
        raise ValueError("Need at least 2 training programs in train features + train best.")

    active_cols = [c for c in FEATURE_COLS if c in train_merged.columns and c in test_features_df.columns]
    X_train = train_merged[active_cols].to_numpy(dtype=float)
    y_train = train_merged["target_label"].astype(str).to_numpy(dtype=object)
    train_progs = train_merged["program"].astype(str).tolist()
    X_test_all = test_features_df[active_cols].to_numpy(dtype=float)

    preds = []
    for i, rec in enumerate(test_features_df.to_dict(orient="records")):
        pred_strategy, nearest_prog = _fit_and_predict(
            X_train, y_train, train_progs, X_test_all[i : i + 1], model_type=model_type
        )
        preds.append(
            {
                "program": str(rec["program"]),
                "family": str(rec.get("family") or bench.get_kernel_family(str(rec["program"]))),
                "v2_strategy": pred_strategy,
                "v2_matched_neighbor": nearest_prog,
            }
        )
    return pd.DataFrame(preds)


def predict_v2_lofo(
    features_df: pd.DataFrame,
    best_df: pd.DataFrame,
    model_type: str = "knn",
) -> pd.DataFrame:
    """
    Leave-One-Family-Out (LOFO) ML predictor (Step 8 v2):
    When predicting for program `i` of family `F`, exclude ALL programs in `family == F`
    from the training set to prevent size-variant data leakage.
    """
    if "family" not in features_df.columns:
        features_df = features_df.copy()
        features_df["family"] = [bench.get_kernel_family(p) for p in features_df["program"]]

    strategy_col = "best_strategy" if "best_strategy" in best_df.columns else "best_passes"
    merged = pd.merge(
        features_df,
        best_df[["program", strategy_col]].rename(columns={strategy_col: "target_label"}),
        on="program",
        how="inner",
    )
    if len(merged) < 2:
        raise ValueError("Need at least 2 programs in both features.csv and best.csv for LOFO CV.")

    active_cols = [c for c in FEATURE_COLS if c in merged.columns]
    X = merged[active_cols].to_numpy(dtype=float)
    programs = merged["program"].tolist()
    families = merged["family"].tolist()
    labels = merged["target_label"].astype(str).tolist()

    preds = []
    for i in range(len(merged)):
        held_out_family = families[i]
        train_idx = [j for j in range(len(merged)) if families[j] != held_out_family]
        if not train_idx:
            train_idx = [j for j in range(len(merged)) if j != i]

        pred_strategy, nearest_prog = _fit_and_predict(
            X[train_idx],
            np.array([labels[j] for j in train_idx], dtype=object),
            [programs[j] for j in train_idx],
            X[i : i + 1],
            model_type=model_type,
        )
        preds.append(
            {
                "program": programs[i],
                "family": held_out_family,
                "v2_strategy": pred_strategy,
                "v2_matched_neighbor": nearest_prog,
            }
        )
    return pd.DataFrame(preds)


def main() -> int:
    parser = argparse.ArgumentParser(description="Decision engine v1 (O2+rules) and v2 (ML LOFO / out-of-sample)")
    parser.add_argument("--bench-dir", type=Path, default=bench.BENCH_DIR, help="Directory containing .c benchmarks")
    parser.add_argument("--features", type=Path, default=feat_mod.FEATURES_CSV, help="Path to target features.csv")
    parser.add_argument("--best", type=Path, default=search_mod.BEST_CSV, help="Path to best.csv (used when --train-best not set)")
    parser.add_argument("--train-features", type=Path, help="Optional separate training features.csv (out-of-sample test mode)")
    parser.add_argument("--train-best", type=Path, help="Optional separate training best.csv (out-of-sample test mode)")
    parser.add_argument("--model", choices=["knn", "tree"], default="knn", help="v2 ML model type")
    parser.add_argument("--output", type=Path, default=PREDICTIONS_CSV, help="Output predictions.csv")
    args = parser.parse_args()

    if not args.features.exists():
        print(f"Missing {args.features}. Run `python scripts/features.py` first.", file=sys.stderr)
        return 1

    feat_df = pd.read_csv(args.features)
    if "family" not in feat_df.columns:
        feat_df["family"] = [bench.get_kernel_family(p) for p in feat_df["program"]]

    programs = feat_df["program"].tolist()
    o2_pipelines = _get_program_o2_pipelines(programs, bench_dir=args.bench_dir)

    v1_strats: List[str] = []
    v1_passes: List[str] = []
    for row in feat_df.to_dict(orient="records"):
        prog = str(row["program"])
        strat = predict_v1_strategy(row)
        v1_strats.append(strat)
        v1_passes.append(predict_v1_rules(row, o2_pipeline=o2_pipelines.get(prog, "default<O2>")))

    out_df = pd.DataFrame({
        "program": programs,
        "family": feat_df["family"].tolist(),
        "v1_strategy": v1_strats,
        "v1_passes": v1_passes,
    })

    if args.train_features and args.train_best:
        if not args.train_features.exists() or not args.train_best.exists():
            print("Missing --train-features or --train-best file.", file=sys.stderr)
            return 1
        train_feat_df = pd.read_csv(args.train_features)
        train_best_df = pd.read_csv(args.train_best)
        v2_df = predict_v2_out_of_sample(train_feat_df, train_best_df, feat_df, model_type=args.model)
        best_map = train_best_df.set_index("program")["best_passes"].to_dict() if "best_passes" in train_best_df.columns else {}
    elif args.best.exists():
        best_df = pd.read_csv(args.best)
        v2_df = predict_v2_lofo(feat_df, best_df, model_type=args.model)
        best_map = best_df.set_index("program")["best_passes"].to_dict() if "best_passes" in best_df.columns else {}
    else:
        v2_df = None
        best_map = {}

    if v2_df is not None:
        out_df = pd.merge(out_df, v2_df.drop(columns=["family"]), on="program", how="left")
        v2_passes: List[str] = []
        for rec in out_df.to_dict(orient="records"):
            prog = str(rec["program"])
            strat = str(rec.get("v2_strategy", "o2_base") or "o2_base")
            o2_p = o2_pipelines.get(prog, "default<O2>")
            if strat == "custom" and rec.get("v2_matched_neighbor") in best_map:
                v2_passes.append(str(best_map[rec["v2_matched_neighbor"]]))
            elif strat.startswith("o2_"):
                v2_passes.append(search_mod.apply_strategy(o2_p, strat))
            else:
                v2_passes.append(strat)
        out_df["v2_passes"] = v2_passes
    else:
        print("[warn] No training best.csv provided/found; generating v1 rule predictions only.")
        out_df["v2_strategy"] = ""
        out_df["v2_matched_neighbor"] = ""
        out_df["v2_passes"] = ""

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(out_df[["program", "family", "v1_strategy", "v2_strategy", "v2_matched_neighbor"]].to_string(index=False))
    print(f"\nSaved predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
