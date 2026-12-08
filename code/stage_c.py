"""
Stage C - model-based and cross-table features.
Adapted from ONODERA's py_prev/902_for_f702_imp0728_head30.py + py/702_prev_imputation.py (f702),
py/398_descrete_lgb.py (f398) and py/trash/701_.py_ (f701).

  f702  risk score of every PREVIOUS application (LightGBM on his top-30 inputs, 5 folds grouped by
        applicant), summarised per applicant: min / mean / max / var / median / q25 / q75
  f398  risk score from the installments "grid" features f318-f322 (LightGBM, 5 stratified folds)
  f701  total credit across current loan + previous Home Credit loans + bureau loans (arithmetic)

Training applicants always get OUT-OF-FOLD scores (from a model that never saw them);
test applicants get the average of the 5 fold models.
"""
import gc

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

import config
from common import load_table, save_table, timer
from features import (KEY, train_ids, test_ids, split_train_test, save_part, start_group, finish_group,
                      group_done, group_features, load_features, label_encode, text_columns)


def _params(lr, colsample):
    return {"objective": "binary", "metric": "auc", "learning_rate": lr, "max_depth": 6, "num_leaves": 63,
            "max_bin": 255, "min_child_weight": 10, "min_data_in_leaf": 150, "reg_lambda": 0.5,
            "reg_alpha": 0.5, "colsample_bytree": colsample, "subsample": 0.9, "bagging_freq": 1,
            "num_threads": config.N_THREADS, "verbose": -1, "seed": config.SEED}


def _cv_predict(X, y, X_test, folds, params, cat=()):
    """Train one model per fold with early stopping (100 rounds).
    Returns out-of-fold predictions for X and the fold-average prediction for X_test."""
    oof = np.zeros(len(X))
    pred = np.zeros(len(X_test))
    for k, (tr, va) in enumerate(folds):
        dtr = lgb.Dataset(X.iloc[tr], y[tr], categorical_feature=list(cat), free_raw_data=True)
        dva = lgb.Dataset(X.iloc[va], y[va], categorical_feature=list(cat), reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=9999, valid_sets=[dva], valid_names=["valid"],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        pred += m.predict(X_test, num_iteration=m.best_iteration) / len(folds)
        print(f"    fold {k + 1}: {m.best_iteration} trees, valid AUC {roc_auc_score(y[va], oof[va]):.5f}", flush=True)
        del m, dtr, dva
        gc.collect()
    print(f"    out-of-fold AUC: {roc_auc_score(y, oof):.5f}", flush=True)
    return oof, pred


# =============================================================================
# f702 - risk of each previous application
# =============================================================================
# his 30 inputs (top 30 of py_prev/LOG/imp_0728.py.csv), without the 'f101_'/'f301_' prefixes
F702_PREV_COLS = [
    "app_DAYS_BIRTH", "app_AMT_ANNUITY", "app_DAYS_LAST_PHONE_CHANGE", "app_AMT_CREDIT", "app_AMT_GOODS_PRICE",
    "app_DAYS_ID_PUBLISH", "app_DAYS_EMPLOYED", "app_DAYS_REGISTRATION", "app_AMT_INCOME_TOTAL",
    "AMT_GOODS_PRICE-d-total_debt", "PRODUCT_COMBINATION",
    "AMT_ANNUITY-m-app_AMT_GOODS_PRICE-d-app_AMT_INCOME_TOTAL", "AMT_ANNUITY-m-app_AMT_CREDIT-d-app_AMT_INCOME_TOTAL",
    "HOUR_APPR_PROCESS_START", "AMT_CREDIT-d-total_debt", "DAYS_DECISION", "CODE_REJECT_REASON", "CHANNEL_TYPE",
    "AMT_ANNUITY-m-app_AMT_INCOME_TOTAL", "NAME_GOODS_CATEGORY", "AMT_ANNUITY-m-app_AMT_ANNUITY-d-app_AMT_INCOME_TOTAL",
    "AMT_CREDIT-d-total_debt_pctchange", "SELLERPLACE_AREA", "AMT_ANNUITY-m-app_AMT_GOODS_PRICE",
    "AMT_ANNUITY-m-app_AMT_CREDIT", "NAME_CASH_LOAN_PURPOSE", "NAME_CLIENT_TYPE",
]
F702_CATS = ["PRODUCT_COMBINATION", "CODE_REJECT_REASON", "CHANNEL_TYPE", "NAME_GOODS_CATEGORY",
             "NAME_CASH_LOAN_PURPOSE", "NAME_CLIENT_TYPE"]
# the 3 installment inputs: (table, column, statistic) per previous loan, last 10 years
F702_INS = [("installments_payments_delay", "DAYS_ENTRY_PAYMENT", "mean", "delay_DAYS_ENTRY_PAYMENT_mean"),
            ("installments_payments", "days_weighted_delay", "max", "days_weighted_delay_max"),
            ("installments_payments_notdelay", "AMT_PAYMENT-d-app_AMT_ANNUITY", "min",
             "notdelay_AMT_PAYMENT-d-app_AMT_ANNUITY_min")]


def _f702_inputs():
    prev = load_table("previous_application", columns=[KEY, "SK_ID_PREV"] + F702_PREV_COLS)
    target = load_table("label")["TARGET"].to_numpy()
    tr_map = pd.Series(target, index=train_ids())
    in_train = prev[KEY].isin(train_ids()).to_numpy()
    in_test = prev[KEY].isin(test_ids()).to_numpy()
    # his py_prev/101: categories label-encoded over train + test previous applications together
    for c in F702_CATS:
        enc = label_encode([prev.loc[in_train | in_test, c]])[0]
        prev[c] = np.nan
        prev.loc[in_train | in_test, c] = enc.to_numpy()
    # his py_prev/301: installment summaries per previous loan
    for table, col, stat, name in F702_INS:
        ins = load_table(table, columns=["SK_ID_PREV", "DAYS_INSTALMENT", col])
        ins = ins[ins["DAYS_INSTALMENT"].between(-365 * 10, 0)]
        s = ins.groupby("SK_ID_PREV")[col].agg(stat)
        prev[name] = prev["SK_ID_PREV"].map(s).astype(np.float32)
        del ins, s
        gc.collect()
    feats = F702_PREV_COLS + [n for *_, n in F702_INS]
    tr = prev.loc[in_train].reset_index(drop=True)
    te = prev.loc[in_test].reset_index(drop=True)
    y = tr[KEY].map(tr_map).to_numpy()
    return tr, te, y, feats


def f702():
    start_group("f702")
    tr, te, y, feats = _f702_inputs()
    print(f"    previous applications: train {len(tr):,}, test {len(te):,}; inputs: {len(feats)}")
    # folds: all applications of one applicant in the same fold (his groups = SK_ID_CURR % 5)
    folds = list(GroupKFold(n_splits=5).split(tr[feats], y, tr[KEY] % 5))
    oof, pred = _cv_predict(tr[feats], y, te[feats], folds, _params(0.02, 0.9), cat=F702_CATS)
    tr["y_pred"], te["y_pred"] = oof, pred
    save_table(pd.concat([tr[[KEY, "SK_ID_PREV", "y_pred"]], te[[KEY, "SK_ID_PREV", "y_pred"]]]), "prev_pred_702")

    out = []
    for d in (tr, te):
        g = d.groupby(KEY)["y_pred"]
        out.append(pd.DataFrame({"prev_y_min": g.min(), "prev_y_mean": g.mean(), "prev_y_max": g.max(),
                                 "prev_y_var": g.var(), "prev_y_median": g.median(),
                                 "prev_y_q25": g.quantile(.25), "prev_y_q75": g.quantile(.75)}))
    agg = pd.concat(out)
    t1, t2 = split_train_test(agg)
    n = save_part("f702", "all", t1.add_prefix("f702_"), t2.add_prefix("f702_"))
    finish_group("f702")
    target = load_table("label")["TARGET"].to_numpy()
    m = t1["prev_y_mean"].notna().to_numpy()
    print(f"    f702: {n} features; applicant-level AUC of prev_y_mean (applicants with history): "
          f"{roc_auc_score(target[m], t1['prev_y_mean'].to_numpy()[m]):.5f}")


# =============================================================================
# f398 - risk score from the installments grid features (f318-f322)
# =============================================================================
def f398():
    start_group("f398")
    grids = [g for g in ["f318", "f319", "f320", "f321", "f322"] if group_done(g)]
    cols = [c for g in grids for c in group_features(g)]
    X = load_features(cols, "train")
    X_test = load_features(cols, "test")
    y = load_table("label")["TARGET"].to_numpy()
    print(f"    inputs: {len(cols)} grid features")
    # (his constant 'cat' column is left out: LightGBM ignores constant columns anyway)
    folds = list(StratifiedKFold(n_splits=5).split(X, y))
    oof, pred = _cv_predict(X, y, X_test, folds, _params(0.01, 0.9))
    n = save_part("f398", "all", pd.DataFrame({"f398_y_pred": oof}), pd.DataFrame({"f398_y_pred": pred}))
    finish_group("f398")
    print(f"    f398: {n} feature")


# =============================================================================
# f701 - total credit across sources
# =============================================================================
def f701():
    start_group("f701")
    app = pd.concat([load_table(w, columns=[KEY, "AMT_CREDIT", "AMT_INCOME_TOTAL"]) for w in ["train", "test"]])
    app_credit = app.groupby(KEY)["AMT_CREDIT"].sum()
    income = app.groupby(KEY)["AMT_INCOME_TOTAL"].sum()
    prev = load_table("previous_application", columns=[KEY, "AMT_CREDIT", "NAME_CONTRACT_STATUS", "active"])
    prev_app = prev[prev["NAME_CONTRACT_STATUS"] == "Approved"].groupby(KEY)["AMT_CREDIT"].sum()
    prev_act = prev[prev["active"] == 1].groupby(KEY)["AMT_CREDIT"].sum()
    bure = load_table("bureau", columns=[KEY, "AMT_CREDIT_SUM"]).groupby(KEY)["AMT_CREDIT_SUM"].sum()
    base = pd.DataFrame(index=app_credit.index)
    for tag, prev_part in [("all_credit", prev_app), ("all_credit-prevact", prev_act)]:
        three = pd.concat([app_credit, prev_part, bure], axis=1).reindex(base.index)
        for s in ["min", "max", "sum", "mean", "std"]:
            base[f"{tag}_{s}"] = getattr(three, s)(axis=1)
        for s in ["min", "max", "sum", "mean", "std"]:
            base[f"{tag}_{s}-dby-income"] = base[f"{tag}_{s}"] / income
    t1, t2 = split_train_test(base)
    n = save_part("f701", "all", t1.add_prefix("f701_"), t2.add_prefix("f701_"))
    finish_group("f701")
    print(f"    f701: {n} features")


# =============================================================================
# Runner
# =============================================================================
SCRIPTS = {"f701": f701, "f398": f398, "f702": f702}


def _run_in_subprocess(name):
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = (f"import warnings; warnings.filterwarnings('ignore'); import stage_c; "
            f"from common import timer\nwith timer('{name}'): stage_c.SCRIPTS[{name!r}]()")
    proc = subprocess.Popen([sys.executable, "-u", "-c", code], cwd=str(Path(__file__).parent),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Stage C failed on '{name}' (exit code {proc.returncode}). "
                           "Re-run the cell to continue: finished parts are skipped.")


def run_stage_c(scripts=None, overwrite=False):
    for name in (scripts or SCRIPTS):
        if group_done(name) and not overwrite:
            print(f"{name}: already done, skipping")
            continue
        _run_in_subprocess(name)
    print("Stage C finished.")
