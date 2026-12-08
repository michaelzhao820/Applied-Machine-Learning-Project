#!/usr/bin/env python3
"""
Random Forest pipeline for the Home Credit Default Risk project (ECE 381K, Group 9).
Owner: Hussam  |  Stage 1, Step 2 -- Random Forest on the 600-feature dataset.

What this script does
---------------------
1. Loads the team's feature-engineered dataset (train + test).
2. Prepares it for a scikit-learn RandomForest (RF cannot handle NaN/inf, unlike
   LightGBM/XGBoost/CatBoost -- so we impute).
3. Tunes hyperparameters using the SHARED fold column (so results are directly
   comparable to Michael's XGBoost and Zimming's CatBoost).
4. Reports 5-fold out-of-fold (OOF) ROC AUC and per-fold AUC.
5. Produces a Kaggle submission (fold-averaged test predictions).
6. Saves OOF predictions (useful later for Stage-2 stacking), feature
   importances, best params, and diagnostic plots.

Data contract (what the files must contain)
-------------------------------------------
TRAIN file: all feature columns + a target column + a fold column (0..4) + id column.
TEST  file: all feature columns + id column (no target, no fold).
Supported formats (auto-detected by extension): .parquet .feather .csv .pkl/.pickle

Column names are configurable below / via CLI. Defaults follow Home Credit
conventions: id=SK_ID_CURR, target=TARGET, fold=fold.

Usage
-----
# Real data (edit the two paths or pass them in):
python train_rf.py --train-path data/train.parquet --test-path data/test.parquet

# Quick smoke test on synthetic data:
python make_synthetic.py
python train_rf.py --train-path data/synthetic/train.parquet \
                   --test-path  data/synthetic/test.parquet --fast

# Skip the hyperparameter search and just use good defaults:
python train_rf.py --train-path ... --test-path ... --no-search
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------------------------------- #
# Configuration (CLI flags override these)
# --------------------------------------------------------------------------- #
DEFAULTS = dict(
    id_col="SK_ID_CURR",
    target_col="TARGET",
    fold_col="fold",
    n_folds=5,
    seed=42,
    # Search: evaluate N random candidates with reduced cost, pick best OOF AUC.
    n_search=12,
    search_trees=200,      # fewer trees while searching
    search_frac=0.5,       # subsample of training rows while searching
    # Final model: full-strength forest, averaged across the 5 fold models.
    final_trees=600,
)

# Hyperparameter grid sampled during the search.
PARAM_GRID = dict(
    max_depth=[10, 14, 18, 24, None],
    max_features=["sqrt", 0.05, 0.1, 0.2],
    min_samples_leaf=[10, 20, 50, 100],
    min_samples_split=[2, 10, 20],
    class_weight=["balanced_subsample", "balanced"],
    criterion=["gini", "entropy"],
)

# Reasonable default used with --no-search (or if search is skipped).
DEFAULT_PARAMS = dict(
    max_depth=18,
    max_features="sqrt",
    min_samples_leaf=50,
    min_samples_split=10,
    class_weight="balanced_subsample",
    criterion="gini",
)


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def load_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find data file: {path}\n"
            "Place the team's feature-engineered dataset here, or pass "
            "--train-path/--test-path. See README.md."
        )
    suf = path.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(path)
    if suf == ".feather":
        return pd.read_feather(path)
    if suf in (".pkl", ".pickle"):
        return pd.read_pickle(path)
    if suf == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {suf}")


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def prepare(train_df, test_df, cfg):
    """Split off id/target/fold, align columns, make everything numeric & finite."""
    id_col, target_col, fold_col = cfg["id_col"], cfg["target_col"], cfg["fold_col"]

    # --- locate the required columns, with graceful fallbacks -------------- #
    if target_col not in train_df.columns:
        raise KeyError(
            f"Target column '{target_col}' not in train. "
            f"Columns look like: {list(train_df.columns[:10])} ... "
            "Pass the right name with --target-col."
        )
    y = train_df[target_col].astype(int).to_numpy()

    if fold_col in train_df.columns:
        folds = train_df[fold_col].astype(int).to_numpy()
        print(f"[folds] Using shared '{fold_col}' column: "
              f"{np.bincount(folds)} rows per fold.")
    else:
        from sklearn.model_selection import StratifiedKFold
        print(f"[folds] WARNING: '{fold_col}' column not found -- generating "
              f"{cfg['n_folds']}-fold stratified splits instead. "
              "Your AUC will NOT be comparable to teammates'. Fix this before reporting.")
        folds = np.empty(len(y), dtype=int)
        skf = StratifiedKFold(cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
        for f, (_, val) in enumerate(skf.split(y, y)):
            folds[val] = f

    # test ids for the submission
    if id_col in test_df.columns:
        test_ids = test_df[id_col].to_numpy()
    else:
        print(f"[ids] WARNING: '{id_col}' not in test -- using a row index for the "
              "submission id. Replace with real SK_ID_CURR before submitting.")
        test_ids = np.arange(len(test_df))

    # train ids -- needed so the OOF file can be JOINED to teammates' OOF preds
    # by applicant for leak-free weighted ensembling.
    if id_col in train_df.columns:
        train_ids = train_df[id_col].to_numpy()
    else:
        print(f"[ids] WARNING: '{id_col}' not in train -- OOF file will key on row "
              "index, which cannot be aligned across models. Add SK_ID_CURR.")
        train_ids = np.arange(len(train_df))

    # --- feature columns = everything except id/target/fold ---------------- #
    drop = {id_col, target_col, fold_col}
    feat_cols = [c for c in train_df.columns if c not in drop]
    # keep only features present in BOTH train and test
    feat_cols = [c for c in feat_cols if c in test_df.columns]
    missing_in_test = [c for c in train_df.columns
                       if c not in drop and c not in test_df.columns]
    if missing_in_test:
        print(f"[align] Dropping {len(missing_in_test)} column(s) absent from test, "
              f"e.g. {missing_in_test[:5]}")

    X = train_df[feat_cols].copy()
    Xt = test_df[feat_cols].copy()

    # --- make non-numeric columns numeric (RF needs numbers) --------------- #
    non_numeric = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric:
        print(f"[encode] {len(non_numeric)} non-numeric column(s) -> ordinal codes "
              f"(e.g. {non_numeric[:5]})")
        for c in non_numeric:
            # factorize on the union so train/test share codes
            combined = pd.concat([X[c].astype("object"), Xt[c].astype("object")])
            codes, _ = pd.factorize(combined)
            X[c] = codes[: len(X)]
            Xt[c] = codes[len(X):]

    # bool -> int
    for c in feat_cols:
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype(np.int8)
            Xt[c] = Xt[c].astype(np.int8)

    # --- +/-inf -> NaN, then median-impute (fit on train only) ------------- #
    X = X.replace([np.inf, -np.inf], np.nan)
    Xt = Xt.replace([np.inf, -np.inf], np.nan)

    n_nan = int(X.isna().to_numpy().sum())
    print(f"[impute] {n_nan:,} missing train cells -> median imputation "
          "(RF cannot consume NaN).")
    imp = SimpleImputer(strategy="median")
    Xv = imp.fit_transform(X).astype(np.float32)
    Xtv = imp.transform(Xt).astype(np.float32)

    print(f"[data] X_train={Xv.shape}  X_test={Xtv.shape}  "
          f"positives={y.mean():.4f}")
    return Xv, y, folds, Xtv, test_ids, train_ids, feat_cols


# --------------------------------------------------------------------------- #
# Cross-validation core
# --------------------------------------------------------------------------- #
def run_cv(params, X, y, folds, cfg, n_estimators, X_test=None,
           row_frac=1.0, collect_test=False, verbose=False):
    """Fold-based OOF evaluation. Optionally average test predictions across folds."""
    rng = np.random.RandomState(cfg["seed"])
    oof = np.zeros(len(y), dtype=np.float64)
    test_pred = (np.zeros(X_test.shape[0]) if (collect_test and X_test is not None)
                 else None)
    importances = np.zeros(X.shape[1], dtype=np.float64)
    per_fold = []

    for f in range(cfg["n_folds"]):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        if row_frac < 1.0:  # subsample training rows (search speed-up)
            keep = rng.rand(len(tr)) < row_frac
            tr = tr[keep]

        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            n_jobs=-1,
            random_state=cfg["seed"] + f,
            **params,
        )
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[va])[:, 1]
        oof[va] = p
        auc = roc_auc_score(y[va], p)
        per_fold.append(auc)
        importances += clf.feature_importances_ / cfg["n_folds"]
        if collect_test and X_test is not None:
            test_pred += clf.predict_proba(X_test)[:, 1] / cfg["n_folds"]
        if verbose:
            print(f"    fold {f}: AUC={auc:.5f}  (train n={len(tr):,})")

    mean_auc = roc_auc_score(y, oof)  # overall OOF AUC
    return dict(oof=oof, test_pred=test_pred, importances=importances,
                per_fold=per_fold, mean_auc=mean_auc)


def sample_params(rng):
    return {k: v[rng.randint(len(v))] for k, v in PARAM_GRID.items()}


def search(X, y, folds, cfg):
    """Randomized search over PARAM_GRID using cheap OOF (fewer trees, subsampled)."""
    rng = np.random.RandomState(cfg["seed"])
    seen, results = set(), []
    print(f"\n[search] {cfg['n_search']} candidates "
          f"({cfg['search_trees']} trees, {int(cfg['search_frac']*100)}% rows)")
    for i in range(cfg["n_search"]):
        for _ in range(20):
            params = sample_params(rng)
            key = tuple(sorted(params.items(), key=lambda kv: kv[0]))
            if key not in seen:
                seen.add(key)
                break
        t0 = time.time()
        res = run_cv(params, X, y, folds, cfg, cfg["search_trees"],
                     row_frac=cfg["search_frac"])
        dt = time.time() - t0
        results.append((res["mean_auc"], params))
        print(f"  [{i+1:2d}/{cfg['n_search']}] OOF AUC={res['mean_auc']:.5f}  "
              f"({dt:.0f}s)  {params}")
    results.sort(key=lambda r: r[0], reverse=True)
    best_auc, best_params = results[0]
    print(f"[search] best search-AUC={best_auc:.5f} -> {best_params}")
    return best_params, results


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def save_plots(y, oof, importances, feat_cols, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[plot] skipped ({e})")
        return

    fpr, tpr, _ = roc_curve(y, oof)
    auc = roc_auc_score(y, oof)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"RF OOF (AUC={auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("Random Forest -- OOF ROC"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(Path(out_dir) / "rf_roc_curve.png", dpi=130)
    plt.close()

    order = np.argsort(importances)[::-1][:30][::-1]
    plt.figure(figsize=(7, 8))
    plt.barh(range(len(order)), importances[order])
    plt.yticks(range(len(order)), [feat_cols[i] for i in order], fontsize=7)
    plt.xlabel("Mean impurity decrease"); plt.title("RF -- top 30 features")
    plt.tight_layout(); plt.savefig(Path(out_dir) / "rf_feature_importance.png", dpi=130)
    plt.close()
    print(f"[plot] saved ROC + feature-importance plots to {out_dir}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Random Forest for Home Credit (Group 9).")
    ap.add_argument("--train-path", default="data/train.parquet")
    ap.add_argument("--test-path", default="data/test.parquet")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--id-col", default=DEFAULTS["id_col"])
    ap.add_argument("--target-col", default=DEFAULTS["target_col"])
    ap.add_argument("--fold-col", default=DEFAULTS["fold_col"])
    ap.add_argument("--no-search", action="store_true",
                    help="Skip the search; use DEFAULT_PARAMS.")
    ap.add_argument("--fast", action="store_true",
                    help="Tiny/fast run for smoke-testing the pipeline.")
    ap.add_argument("--n-search", type=int, default=DEFAULTS["n_search"])
    ap.add_argument("--search-trees", type=int, default=DEFAULTS["search_trees"])
    ap.add_argument("--search-frac", type=float, default=DEFAULTS["search_frac"])
    ap.add_argument("--final-trees", type=int, default=DEFAULTS["final_trees"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    cfg.update(id_col=args.id_col, target_col=args.target_col, fold_col=args.fold_col,
               seed=args.seed, n_search=args.n_search, search_trees=args.search_trees,
               search_frac=args.search_frac, final_trees=args.final_trees)
    if args.fast:  # keep it quick just to prove the pipeline runs end-to-end
        cfg.update(n_search=4, search_trees=60, search_frac=0.6, final_trees=120)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("Random Forest -- Home Credit Default Risk (Group 9, Stage 1 Step 2)")
    print("=" * 70)

    train_df = load_table(args.train_path)
    test_df = load_table(args.test_path)
    print(f"[load] train={train_df.shape}  test={test_df.shape}")

    X, y, folds, X_test, test_ids, train_ids, feat_cols = prepare(train_df, test_df, cfg)

    # ---- hyperparameter search ------------------------------------------- #
    if args.no_search:
        best_params = dict(DEFAULT_PARAMS)
        print(f"\n[search] skipped -> default params {best_params}")
        search_log = []
    else:
        best_params, search_log = search(X, y, folds, cfg)

    # ---- final 5-fold model (full strength) + test predictions ----------- #
    print(f"\n[final] 5-fold OOF with {cfg['final_trees']} trees, params={best_params}")
    t0 = time.time()
    final = run_cv(best_params, X, y, folds, cfg, cfg["final_trees"],
                   X_test=X_test, collect_test=True, verbose=True)
    print(f"[final] per-fold AUC: "
          f"{', '.join(f'{a:.5f}' for a in final['per_fold'])}")
    print(f"[final] mean OOF ROC AUC = {final['mean_auc']:.5f}  "
          f"(+/- {np.std(final['per_fold']):.5f})   [{time.time()-t0:.0f}s]")

    # ---- save everything -------------------------------------------------- #
    pd.DataFrame({cfg["id_col"]: test_ids, cfg["target_col"]: final["test_pred"]}) \
        .to_csv(out_dir / "rf_submission.csv", index=False)

    pd.DataFrame({cfg["id_col"]: train_ids, "rf_oof_pred": final["oof"],
                  "target": y, "fold": folds}) \
        .to_csv(out_dir / "rf_oof_predictions.csv", index=False)

    pd.DataFrame({"feature": feat_cols, "importance": final["importances"]}) \
        .sort_values("importance", ascending=False) \
        .to_csv(out_dir / "rf_feature_importances.csv", index=False)

    with open(out_dir / "rf_best_params.json", "w") as fh:
        json.dump(dict(best_params=best_params,
                       final_trees=cfg["final_trees"],
                       mean_oof_auc=final["mean_auc"],
                       per_fold_auc=final["per_fold"]), fh, indent=2)

    pd.DataFrame(
        [{"fold": f, "auc": a} for f, a in enumerate(final["per_fold"])]
        + [{"fold": "mean", "auc": final["mean_auc"]},
           {"fold": "std", "auc": float(np.std(final["per_fold"]))}]
    ).to_csv(out_dir / "rf_cv_scores.csv", index=False)

    save_plots(y, final["oof"], final["importances"], feat_cols, out_dir)

    print("\n" + "=" * 70)
    print("DONE. Outputs in:", out_dir.resolve())
    print("  rf_submission.csv         -> upload to Kaggle")
    print("  rf_oof_predictions.csv    -> for Stage-2 stacking")
    print("  rf_cv_scores.csv          -> validation AUC to report")
    print("  rf_feature_importances.csv, rf_best_params.json, *.png")
    print("=" * 70)


if __name__ == "__main__":
    main()
