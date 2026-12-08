"""Final CV with the best params at a lower learning rate (step 5.6), then full-data
training + Kaggle submissions (step 6).

    python final.py [--lr 0.025]
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from config import CB_DIR, LOG_DIR, ID_COL, LGBM_REF_AUC
from cv import run_cv, get_logger, save_oof, BASE_PARAMS
from load_data import load_data

logger = get_logger("final", "final.log")
MODEL_DIR = CB_DIR / "models"


def check_submission(df, n_test):
    assert len(df) == n_test, (len(df), n_test)
    assert df["TARGET"].notna().all() and df[ID_COL].is_unique
    assert df["TARGET"].between(0, 1).all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, default=0.025)
    a = ap.parse_args()
    MODEL_DIR.mkdir(exist_ok=True)
    tb = json.load(open(LOG_DIR / "tune_best.json"))
    params = {**tb["params"], "learning_rate": a.lr}
    json.dump({"params": params, "tuning_mean_auc_at_lr_0.05": tb["tuning_mean_auc"], "tuning_trial": tb["trial"]},
              open(CB_DIR / "best_params.json", "w"), indent=2)
    data = load_data()
    logger.info(f"final CV params={params}")

    # ---- Step 5.6: final 5-fold CV (reported validation score)
    res, oof, test_foldavg, models = run_cv(params, data, logger, predict_test=True, verbose=1000, keep_models=True)
    for k, m in enumerate(models):
        m.save_model(str(MODEL_DIR / f"cb_fold{k}.cbm"))
    res["lgbm_reference_auc"] = LGBM_REF_AUC
    save_oof(CB_DIR / "oof_catboost.csv", data, oof)
    n_test = len(data["test_ids"])
    sub_fa = pd.DataFrame({ID_COL: data["test_ids"], "TARGET": test_foldavg})
    check_submission(sub_fa, n_test)
    sub_fa.to_csv(CB_DIR / "submission_catboost_foldavg.csv", index=False)

    # ---- Step 6: full-data model
    n_iter = int(round(np.mean(res["best_iteration"]) * 1.15))
    full_p = {**BASE_PARAMS, **params, "iterations": n_iter}
    for k in ("od_type", "od_wait", "use_best_model"):
        full_p.pop(k)
    logger.info(f"full training: iterations = mean{res['best_iteration']} * 1.15 = {n_iter}")
    t0 = time.time()
    model = CatBoostClassifier(**full_p, verbose=1000)
    model.fit(Pool(data["X_train"], data["y_train"], cat_features=data["cat_features"]))
    full_time = time.time() - t0
    model.save_model(str(CB_DIR / "final_model.cbm"))
    pred = model.predict_proba(data["X_test"])[:, 1]
    pd.DataFrame({ID_COL: data["test_ids"], "pred": pred}).to_csv(CB_DIR / "test_pred_catboost.csv", index=False)
    sub = pd.DataFrame({ID_COL: data["test_ids"], "TARGET": pred})
    check_submission(sub, n_test)
    sub.to_csv(CB_DIR / "submission_catboost.csv", index=False)

    fi = pd.DataFrame({"feature": data["X_train"].columns,
                       "importance": model.get_feature_importance(type="PredictionValuesChange")})
    fi.sort_values("importance", ascending=False).to_csv(CB_DIR / "feature_importance.csv", index=False)

    res.update(full_model_iterations=n_iter, full_model_time_s=full_time,
               corr_full_vs_foldavg=float(np.corrcoef(pred, test_foldavg)[0, 1]))
    json.dump(res, open(CB_DIR / "cv_results.json", "w"), indent=2)
    logger.info(f"FINAL CV mean AUC={res['mean_auc']:.5f} ± {res['std_auc']:.5f}, OOF AUC={res['oof_auc']:.5f}; "
                f"full model {n_iter} it in {full_time/60:.1f} min; submissions written ({n_test} rows)")


if __name__ == "__main__":
    main()
