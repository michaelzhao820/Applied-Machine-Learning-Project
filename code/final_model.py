"""
Final feature set + full-data LightGBM.

export_top_n(600)  -> one tidy dataset with the top-600 ranked features, for ANY model later:
    WORK_DIR/final/train_top600.parquet   SK_ID_CURR, TARGET, fold, 600 features (in rank order)
    WORK_DIR/final/test_top600.parquet    SK_ID_CURR, 600 features
    WORK_DIR/final/features_top600.csv    feature, rank, categorical (True = label-encoded category)
  'fold' is the saved 5-fold assignment from Round 3, so every model can be compared on the same folds.

train_full(600)    -> ONE LightGBM on ALL training applicants with those features (textbook refit),
  his final settings; number of trees = Round-3 CV best iteration x 1.25 (each CV model saw 4/5 of the data).
    WORK_DIR/final/lgbm_full_top600.txt          the model
    WORK_DIR/final/importance_full_top600.csv    feature importance (real names)
    WORK_DIR/final/submission_full_top600.csv    Kaggle file (SK_ID_CURR, TARGET)
"""
import gc
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

import config
from common import load_table, timer
from features import KEY, load_matrix, test_ids, train_ids
from stage_d import P_FINAL, _importance, _is_cat, _params, sel_dir


def final_dir():
    p = config.WORK_DIR / "final"
    p.mkdir(parents=True, exist_ok=True)
    return p


def export_top_n(n=600):
    names = pd.read_csv(sel_dir() / "ranking.csv")["feature"].head(n).tolist()
    with timer(f"export top {n} features"):
        y = load_table("label")["TARGET"].to_numpy()
        fold = pd.read_csv(sel_dir() / "folds.csv")["fold"].to_numpy()
        for which in ["train", "test"]:
            X = load_matrix(names, which)
            df = pd.DataFrame(X, columns=names)
            del X
            ids = train_ids() if which == "train" else test_ids()
            df.insert(0, KEY, ids.astype(np.int64))
            if which == "train":
                df.insert(1, "TARGET", y.astype(np.int8))
                df.insert(2, "fold", fold.astype(np.int8))
            df.to_parquet(final_dir() / f"{which}_top{n}.parquet", index=False, compression="zstd")
            print(f"    {which}: {df.shape[0]:,} rows x {df.shape[1]:,} columns", flush=True)
            del df
            gc.collect()
        info = pd.DataFrame({"feature": names, "rank": np.arange(1, n + 1),
                             "categorical": [_is_cat(c) for c in names]})
        info.to_csv(final_dir() / f"features_top{n}.csv", index=False)
        print(f"    {int(info['categorical'].sum())} of the {n} features are label-encoded categories")
    print(f"Saved in {final_dir()}")


def load_top_n(n=600, which="train"):
    """Load the exported dataset (for any model). Returns a DataFrame."""
    return pd.read_parquet(final_dir() / f"{which}_top{n}.parquet")


def train_full(n=600, scale=1.25):
    info = json.loads((sel_dir("round3", f"top{n}") / "summary.json").read_text())
    trees = int(round(info["trees"] * scale))
    feats = pd.read_csv(final_dir() / f"features_top{n}.csv")
    names = feats["feature"].tolist()
    cats = [i for i, c in enumerate(feats["categorical"]) if c]

    tr = load_top_n(n, "train")
    y = tr["TARGET"].to_numpy()
    X = tr[names].to_numpy(dtype=np.float32)
    del tr
    gc.collect()
    d = lgb.Dataset(X, y, feature_name=[f"c{i}" for i in range(n)], categorical_feature=cats,
                    free_raw_data=True, params={"max_bin": 255, "bin_construct_sample_cnt": 100_000, "verbose": -1})
    d.construct()
    del X
    gc.collect()
    with timer(f"LightGBM on all {len(y):,} training applicants: top {n} features, {trees} trees"):
        model = lgb.train(_params(P_FINAL), d, num_boost_round=trees)
    model.save_model(str(final_dir() / f"lgbm_full_top{n}.txt"))
    _importance([model], names).to_csv(final_dir() / f"importance_full_top{n}.csv", index=False)

    te = load_top_n(n, "test")
    pred = model.predict(te[names].to_numpy(dtype=np.float32))
    sub = pd.DataFrame({KEY: te[KEY].astype(int), "TARGET": pred})
    sub.to_csv(final_dir() / f"submission_full_top{n}.csv", index=False)
    msg = f"    Kaggle file: {final_dir() / f'submission_full_top{n}.csv'}"
    cv_file = sel_dir("round3", f"top{n}") / "test_pred.csv"
    if cv_file.exists():
        rho = pd.Series(pred).rank().corr(pd.read_csv(cv_file)["TARGET"].rank())
        msg += f"\n    rank correlation with the 5-fold-average predictions: {rho:.4f}"
    print(msg)


# runners (own process -> memory released afterwards)
def _run(code_line, label):
    from stage_d import _run_in_subprocess
    _run_in_subprocess(f"import final_model\n{code_line}", label)


def run_export(n=600):
    _run(f"final_model.export_top_n({n})", "export")


def run_train_full(n=600, scale=1.25):
    _run(f"final_model.train_full({n}, {scale})", "full-data LightGBM")
