"""5-fold CV for CatBoost using the fixed `fold` column (spec step 4).

    python cv.py                      # baseline: depth=6, lr=0.05, l2=3, iterations=10000
    python cv.py --params p.json --name final --save-oof --predict-test
"""
import argparse
import json
import logging
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from config import SMOKE, CB_DIR, LOG_DIR, SEED, N_FOLDS, ID_COL, TARGET, FOLD_COL

BASE_PARAMS = dict(
    loss_function="Logloss", eval_metric="AUC", task_type="GPU", devices="0",
    iterations=10000, od_type="Iter", od_wait=200, use_best_model=True,
    random_seed=SEED, allow_writing_files=False,
)
if SMOKE:
    BASE_PARAMS.update(iterations=300, od_wait=30)
BASELINE = dict(depth=6, learning_rate=0.05, l2_leaf_reg=3)


def get_logger(name, filename):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S")
        for h in (logging.FileHandler(LOG_DIR / filename), logging.StreamHandler()):
            h.setFormatter(fmt)
            logger.addHandler(h)
    return logger


def run_cv(params, data, logger=None, on_fold=None, predict_test=False, verbose=0, keep_models=False):
    """Train on 4 folds, validate on the 5th, for each value of the `fold` column.

    on_fold(k, fold_auc, running_mean) may raise optuna.TrialPruned to stop early.
    """
    p = {**BASE_PARAMS, **params}
    X, y, folds, cat = data["X_train"], data["y_train"], data["folds"], data["cat_features"]
    oof = np.full(len(y), np.nan)
    test_pred = np.zeros(len(data["X_test"])) if predict_test else None
    aucs, iters, times, models = [], [], [], []
    for k in range(N_FOLDS):
        t0 = time.time()
        tr, va = folds != k, folds == k
        model = CatBoostClassifier(**p, verbose=verbose)
        model.fit(Pool(X[tr], y[tr], cat_features=cat), eval_set=Pool(X[va], y[va], cat_features=cat))
        oof[va] = model.predict_proba(X[va])[:, 1]
        auc = roc_auc_score(y[va], oof[va])
        aucs.append(auc)
        iters.append(int(model.get_best_iteration()))
        times.append(time.time() - t0)
        if predict_test:
            test_pred += model.predict_proba(data["X_test"])[:, 1] / N_FOLDS
        if keep_models:
            models.append(model)
        if logger:
            logger.info(f"  fold {k}: AUC={auc:.5f} best_iter={iters[-1]} time={times[-1]:.0f}s")
        if on_fold:
            on_fold(k, auc, float(np.mean(aucs)))
    res = dict(
        params=p, fold_auc=aucs, mean_auc=float(np.mean(aucs)), std_auc=float(np.std(aucs)),
        best_iteration=iters, oof_auc=float(roc_auc_score(y, oof)), fold_time_s=times,
        total_time_s=float(sum(times)),
    )
    if logger:
        logger.info(f"  mean AUC={res['mean_auc']:.5f} ± {res['std_auc']:.5f} | OOF AUC={res['oof_auc']:.5f} | "
                    f"best_iter={iters} | {res['total_time_s']/60:.1f} min")
    return res, oof, test_pred, models


def save_oof(path, data, oof):
    pd.DataFrame({ID_COL: data["train_ids"], FOLD_COL: data["folds"], TARGET: data["y_train"],
                  "oof_pred": oof}).to_csv(path, index=False)


def main():
    from load_data import load_data
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", help="json file with params (default: baseline)")
    ap.add_argument("--name", default="baseline")
    ap.add_argument("--save-oof", action="store_true")
    ap.add_argument("--predict-test", action="store_true")
    a = ap.parse_args()
    params = json.load(open(a.params)) if a.params else BASELINE
    logger = get_logger(f"cv_{a.name}", f"cv_{a.name}.log")
    data = load_data()
    logger.info(f"CV '{a.name}' X_train={data['X_train'].shape} cat={len(data['cat_features'])} params={params}")
    res, oof, test_pred, _ = run_cv(params, data, logger, predict_test=a.predict_test, verbose=500)
    json.dump(res, open(LOG_DIR / f"cv_{a.name}.json", "w"), indent=2)
    np.save(LOG_DIR / f"oof_{a.name}.npy", oof)
    if a.save_oof:
        save_oof(CB_DIR / f"oof_catboost_{a.name}.csv", data, oof)
    if test_pred is not None:
        np.save(LOG_DIR / f"testpred_foldavg_{a.name}.npy", test_pred)


if __name__ == "__main__":
    main()
