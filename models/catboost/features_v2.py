"""Incremental (target-free) features on top of work/features_*.parquet.

Writes work/features_v2_extra.parquet keyed by SK_ID_CURR, with column-name prefixes so groups
can be ablated independently:
    RATE_*   implied interest rate / predicted loan term (current app via a term model fit on
             previous_application; previous apps directly from CNT_PAYMENT)
    BEH_*    behavioural recency/trend features (installments per loan, bureau gaps & annuity,
             recent refusals)
    CAT_*    extra raw categoricals for CatBoost's native handling (strings)

No TARGET is used anywhere, so no fold-aware computation is needed.

    python opt/features_v2.py
"""
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW_DIR, WORK_DIR, ID_COL  # noqa: E402

OUT = WORK_DIR / "features_v2_extra.parquet"
DAYS_NA = 365243


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def implied_rate(P, A, n, lo=1e-7, hi=0.5, it=60):
    """Monthly rate r solving A = P r / (1 - (1+r)^-n) (vectorised bisection). NaN if A*n <= P."""
    P, A, n = (np.asarray(v, dtype="float64") for v in (P, A, n))
    ok = (P > 0) & (A > 0) & (n > 0) & (A * n > P * 1.0001)
    r = np.full(P.shape, np.nan)
    lo_, hi_ = np.full(ok.sum(), lo), np.full(ok.sum(), hi)
    Pk, Ak, nk = P[ok], A[ok], n[ok]
    for _ in range(it):
        mid = (lo_ + hi_) / 2
        ann = Pk * mid / (1 - (1 + mid) ** (-nk))
        big = ann > Ak
        hi_ = np.where(big, mid, hi_)
        lo_ = np.where(big, lo_, mid)
    r[ok] = (lo_ + hi_) / 2
    return r


TERM_FEATS = ["AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "CREDIT_ANNUITY", "GOODS_CREDIT"]


def term_frame(df):
    X = df[["AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]].astype("float64").copy()
    X["CREDIT_ANNUITY"] = X["AMT_CREDIT"] / X["AMT_ANNUITY"]
    X["GOODS_CREDIT"] = X["AMT_GOODS_PRICE"] / X["AMT_CREDIT"]
    return X[TERM_FEATS]


def main():
    t0 = time.time()
    app = pd.concat([pd.read_csv(RAW_DIR / f"application_{s}.csv",
                                 usecols=[ID_COL, "NAME_CONTRACT_TYPE", "AMT_CREDIT", "AMT_ANNUITY",
                                          "AMT_GOODS_PRICE", "AMT_INCOME_TOTAL"]) for s in ("train", "test")],
                    ignore_index=True).set_index(ID_COL)
    prev = pd.read_csv(RAW_DIR / "previous_application.csv")
    for c in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
        prev.loc[prev[c] == DAYS_NA, c] = np.nan
    out = pd.DataFrame(index=app.index)

    # ------------------------------------------------------------------ RATE: term model
    cash = prev[(prev["NAME_CONTRACT_TYPE"] == "Cash loans") & (prev["CNT_PAYMENT"] > 0)
                & (prev["AMT_ANNUITY"] > 0) & (prev["AMT_CREDIT"] > 0)]
    Xt, yt = term_frame(cash), cash["CNT_PAYMENT"].values
    rng = np.random.default_rng(0)
    hold = rng.random(len(Xt)) < 0.1
    m = lgb.train(dict(objective="regression_l1", learning_rate=0.1, num_leaves=63, verbose=-1, n_jobs=8, seed=0),
                  lgb.Dataset(Xt[~hold], yt[~hold]), 600, valid_sets=[lgb.Dataset(Xt[hold], yt[hold])],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    mae = np.abs(m.predict(Xt[hold], num_iteration=m.best_iteration) - yt[hold]).mean()
    log(f"term model on {len(Xt)} prev cash loans: holdout MAE {mae:.2f} months (std of target {yt.std():.1f})")
    is_cash = (app["NAME_CONTRACT_TYPE"] == "Cash loans").values
    term = np.full(len(app), np.nan)
    term[is_cash] = m.predict(term_frame(app[is_cash]), num_iteration=m.best_iteration)
    out["RATE_PRED_TERM"] = term
    out["RATE_PRED_RATE"] = implied_rate(app["AMT_CREDIT"], app["AMT_ANNUITY"], term)
    out["RATE_PRED_TOTAL_INTEREST"] = app["AMT_ANNUITY"] * term / app["AMT_CREDIT"] - 1
    out["RATE_PRED_TERM_X_ANNUITY_INCOME"] = term * app["AMT_ANNUITY"] / app["AMT_INCOME_TOTAL"]

    # previous applications: exact implied rate from CNT_PAYMENT
    prev["IMPL_RATE"] = implied_rate(prev["AMT_CREDIT"], prev["AMT_ANNUITY"], prev["CNT_PAYMENT"])
    prev["TOTAL_INTEREST"] = prev["AMT_ANNUITY"] * prev["CNT_PAYMENT"] / prev["AMT_CREDIT"].replace(0, np.nan) - 1
    appr = prev[prev["NAME_CONTRACT_STATUS"] == "Approved"]
    g = appr.groupby(ID_COL)
    for c in ("IMPL_RATE", "TOTAL_INTEREST"):
        out[f"RATE_PREV_APPR_{c}_MEAN"] = g[c].mean()
        out[f"RATE_PREV_APPR_{c}_MAX"] = g[c].max()
        out[f"RATE_PREV_APPR_{c}_MIN"] = g[c].min()
    gc_ = prev[prev["NAME_CONTRACT_TYPE"] == "Cash loans"].groupby(ID_COL)["IMPL_RATE"]
    out["RATE_PREV_CASH_IMPL_RATE_MEAN"] = gc_.mean()
    last = prev.sort_values("DAYS_DECISION").groupby(ID_COL).tail(1).set_index(ID_COL)
    out["RATE_PREV_LAST_IMPL_RATE"] = last["IMPL_RATE"]
    out["RATE_CUR_MINUS_PREV_RATE"] = out["RATE_PRED_RATE"] - out["RATE_PREV_APPR_IMPL_RATE_MEAN"]
    out["RATE_CUR_CREDIT_TO_PREV_APPR_MAX"] = app["AMT_CREDIT"] / g["AMT_CREDIT"].max()
    log("RATE features done")

    # ------------------------------------------------------------------ BEH: previous applications recency
    p = prev.sort_values([ID_COL, "DAYS_DECISION"])
    p["RANK_DESC"] = p.groupby(ID_COL).cumcount(ascending=False)
    last3 = p[p["RANK_DESC"] < 3]
    p["REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype(float)
    last3 = last3.assign(REFUSED=(last3["NAME_CONTRACT_STATUS"] == "Refused").astype(float))
    out["BEH_PREV_LAST3_REFUSED_FRAC"] = last3.groupby(ID_COL)["REFUSED"].mean()
    out["BEH_PREV_DAYS_SINCE_LAST_REFUSED"] = p[p["REFUSED"] == 1].groupby(ID_COL)["DAYS_DECISION"].max()
    out["BEH_PREV_DAYS_SINCE_LAST_APPROVED"] = appr.groupby(ID_COL)["DAYS_DECISION"].max()
    act = appr[appr["DAYS_LAST_DUE"].isna() & appr["DAYS_FIRST_DUE"].notna()]  # loans with no end yet
    out["BEH_PREV_ACTIVE_CNT"] = act.groupby(ID_COL).size()
    out["BEH_PREV_ACTIVE_ANNUITY_SUM"] = act.groupby(ID_COL)["AMT_ANNUITY"].sum()
    out["BEH_PREV_ACTIVE_ANNUITY_INCOME"] = out["BEH_PREV_ACTIVE_ANNUITY_SUM"] / app["AMT_INCOME_TOTAL"]
    del p, last3

    # ------------------------------------------------------------------ BEH: installments per loan
    ins = pd.read_csv(RAW_DIR / "installments_payments.csv")
    ins["DPD"] = (ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]).clip(lower=0)
    ins["SHORT"] = (ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]).clip(lower=0) / (ins["AMT_INSTALMENT"] + 1)
    ins = ins.sort_values(["SK_ID_PREV", "DAYS_INSTALMENT"])
    ins["RK"] = ins.groupby("SK_ID_PREV").cumcount(ascending=False)
    l3 = ins[ins["RK"] < 3].groupby(["SK_ID_CURR", "SK_ID_PREV"])[["DPD", "SHORT"]].mean()
    gl = l3.groupby(level=0)
    out["BEH_INS_LAST3_DPD_MAXLOAN"] = gl["DPD"].max()
    out["BEH_INS_LAST3_DPD_MEANLOAN"] = gl["DPD"].mean()
    out["BEH_INS_LAST3_SHORT_MAXLOAN"] = gl["SHORT"].max()
    # trend: DPD in the last 12 months minus DPD before that
    r = ins[ins["DAYS_INSTALMENT"] >= -365].groupby("SK_ID_CURR")["DPD"].mean()
    o = ins[ins["DAYS_INSTALMENT"] < -365].groupby("SK_ID_CURR")["DPD"].mean()
    out["BEH_INS_DPD_TREND"] = r - o
    # exponentially recency-weighted lateness (half-life 1 year)
    w = np.exp(ins["DAYS_INSTALMENT"].clip(upper=0) / 365 * np.log(2))
    tmp = pd.DataFrame({ID_COL: ins["SK_ID_CURR"], "w": w, "wl": w * (ins["DPD"] > 0), "wd": w * ins["DPD"]})
    s = tmp.groupby(ID_COL)[["w", "wl", "wd"]].sum()
    out["BEH_INS_EWM_LATE"] = s["wl"] / s["w"]
    out["BEH_INS_EWM_DPD"] = s["wd"] / s["w"]
    del ins, l3, tmp
    log("installment BEH done")

    # ------------------------------------------------------------------ BEH: bureau
    b = pd.read_csv(RAW_DIR / "bureau.csv").sort_values([ID_COL, "DAYS_CREDIT"])
    b["GAP"] = b.groupby(ID_COL)["DAYS_CREDIT"].diff()
    gb = b.groupby(ID_COL)
    out["BEH_BURO_GAP_MEAN"] = gb["GAP"].mean()
    out["BEH_BURO_GAP_MIN"] = gb["GAP"].min()
    ba = b[b["CREDIT_ACTIVE"] == "Active"]
    out["BEH_BURO_ACTIVE_ANNUITY_SUM"] = ba.groupby(ID_COL)["AMT_ANNUITY"].sum(min_count=1)
    out["BEH_BURO_ACTIVE_ANNUITY_INCOME"] = out["BEH_BURO_ACTIVE_ANNUITY_SUM"] / app["AMT_INCOME_TOTAL"]
    out["BEH_TOTAL_ANNUITY_INCOME_V2"] = (app["AMT_ANNUITY"].fillna(0) + out["BEH_BURO_ACTIVE_ANNUITY_SUM"].fillna(0)
                                          + out["BEH_PREV_ACTIVE_ANNUITY_SUM"].fillna(0)) / app["AMT_INCOME_TOTAL"]
    out["BEH_BURO_ACTIVE_ENDDATE_MAX"] = ba.groupby(ID_COL)["DAYS_CREDIT_ENDDATE"].max()
    out["BEH_BURO_CREDITS_LAST_90D"] = b[b["DAYS_CREDIT"] >= -90].groupby(ID_COL).size()
    log("bureau BEH done")

    # ------------------------------------------------------------------ CAT: extra raw categoricals
    for c in ["NAME_SELLER_INDUSTRY", "NAME_CASH_LOAN_PURPOSE", "SELLERPLACE_AREA", "NAME_CLIENT_TYPE",
              "NAME_PRODUCT_TYPE", "NAME_PAYMENT_TYPE"]:
        out[f"CAT_PREV_LAST_{c}"] = last[c].astype(str)
    lb = b.groupby(ID_COL).tail(1).set_index(ID_COL)
    out["CAT_BURO_LAST_CREDIT_TYPE"] = lb["CREDIT_TYPE"]
    out["CAT_BURO_LAST_CREDIT_ACTIVE"] = lb["CREDIT_ACTIVE"]

    cats = [c for c in out.columns if c.startswith("CAT_")]
    for c in cats:
        out[c] = out[c].astype(object).where(out[c].notna(), "NA").astype(str)
    num = [c for c in out.columns if c not in cats]
    out[num] = out[num].replace([np.inf, -np.inf], np.nan).astype("float32")
    out.reset_index().to_parquet(OUT, index=False)
    log(f"saved {OUT} {out.shape}: RATE={sum(c.startswith('RATE_') for c in out)}, "
        f"BEH={sum(c.startswith('BEH_') for c in out)}, CAT={len(cats)}; {time.time()-t0:.0f}s")
    print(out[num].describe().T[["count", "mean", "min", "max"]].to_string())


if __name__ == "__main__":
    main()
