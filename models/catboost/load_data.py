"""Load engineered features and run the data checks (spec step 3).

Usage:
    from load_data import load_data
    d = load_data()   # dict: X_train, y_train, X_test, folds, train_ids, test_ids, cat_features
    python load_data.py   -> runs checks, writes logs/data_checks.log + logs/data_checks.json
"""
import json
import logging

import numpy as np
import pandas as pd

from config import SMOKE, TRAIN_FEAT, TEST_FEAT, ID_COL, TARGET, FOLD_COL, NON_FEATURES, LOG_DIR, N_FOLDS


def _prepare(df, feat_cols):
    X = df[feat_cols].copy()
    cat = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in feat_cols if c not in cat]
    X[num] = X[num].replace([np.inf, -np.inf], np.nan).astype("float32")
    for c in cat:  # CatBoost needs str/int categories without NaN; use plain object dtype
        X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(str).astype(object)
    return X, cat


def load_data(columns=None):
    train = pd.read_parquet(TRAIN_FEAT, columns=columns)
    test = pd.read_parquet(TEST_FEAT, columns=[c for c in columns if c not in (TARGET, FOLD_COL)] if columns else None)
    if SMOKE:
        train, test = train.sample(20000, random_state=0).reset_index(drop=True), test.head(2000)
    feat_cols = [c for c in train.columns if c not in NON_FEATURES]
    X_train, cat = _prepare(train, feat_cols)
    X_test, _ = _prepare(test, feat_cols)
    return dict(
        X_train=X_train, y_train=train[TARGET].astype(int).values, X_test=X_test,
        folds=train[FOLD_COL].astype(int).values, train_ids=train[ID_COL].values,
        test_ids=test[ID_COL].values, cat_features=cat,
    )


def run_checks():
    log = logging.getLogger("checks")
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        handlers=[logging.FileHandler(LOG_DIR / "data_checks.log", mode="w"), logging.StreamHandler()])
    raw_tr, raw_te = pd.read_parquet(TRAIN_FEAT), pd.read_parquet(TEST_FEAT)
    n_inf_raw = int(np.isinf(raw_tr.select_dtypes("number").to_numpy(dtype="float64", na_value=np.nan)).sum())
    d = load_data()
    Xtr, Xte, y, folds = d["X_train"], d["X_test"], d["y_train"], d["folds"]
    res = {}
    res["X_train_shape"], res["X_test_shape"] = list(Xtr.shape), list(Xte.shape)
    res["pos_rate"] = float(y.mean())
    log.info(f"X_train {Xtr.shape}  X_test {Xte.shape}  positive rate {y.mean():.4%}")

    vals = sorted(np.unique(folds).tolist())
    res["fold_values"] = vals
    assert vals == list(range(N_FOLDS)), vals
    res["folds"] = {}
    for k in vals:
        m = folds == k
        res["folds"][k] = {"n": int(m.sum()), "pos_rate": float(y[m].mean())}
        log.info(f"fold {k}: n={m.sum():6d}  pos_rate={y[m].mean():.4%}")

    leaked = [c for c in Xtr.columns if c in NON_FEATURES or "TARGET" in c.upper() or c.lower() == "fold"]
    res["leaked_columns"] = leaked
    log.info(f"non-feature columns in features: {leaked or 'none'}  (excluded: {NON_FEATURES})")

    same = list(Xtr.columns) == list(Xte.columns)
    res["train_test_columns_identical"] = same
    log.info(f"train/test feature names & order identical: {same}")
    assert same

    res["inf_values_in_raw_parquet"] = n_inf_raw
    log.info(f"inf values in parquet: {n_inf_raw} (any inf is replaced by NaN in load_data)")
    miss = Xtr.isna().mean()
    res["missing_overall"] = float(Xtr.isna().to_numpy().mean())
    res["n_cols_missing_gt_50pct"] = int((miss > 0.5).sum())
    res["n_cols_missing_gt_90pct"] = int((miss > 0.9).sum())
    res["top_missing"] = miss.sort_values(ascending=False).head(10).round(4).to_dict()
    log.info(f"overall missing {res['missing_overall']:.2%}; cols >50% missing: {res['n_cols_missing_gt_50pct']}, >90%: {res['n_cols_missing_gt_90pct']}")

    res["cat_features"] = d["cat_features"]
    log.info(f"{len(d['cat_features'])} categorical columns -> cat_features: {d['cat_features']}")
    nunq = {c: int(Xtr[c].nunique()) for c in d["cat_features"]}
    res["cat_cardinality"] = nunq
    log.info(f"cardinalities: {nunq}")
    num_dtypes = Xtr.drop(columns=d["cat_features"]).dtypes.astype(str).value_counts().to_dict()
    res["numeric_dtypes"] = num_dtypes
    log.info(f"numeric dtypes: {num_dtypes}; train memory {Xtr.memory_usage(deep=True).sum()/2**30:.2f} GB")
    res["test_ids_unique"] = bool(pd.Series(d["test_ids"]).is_unique)
    res["n_test"] = int(len(d["test_ids"]))
    json.dump(res, open(LOG_DIR / "data_checks.json", "w"), indent=2, default=str)
    return res


if __name__ == "__main__":
    run_checks()
