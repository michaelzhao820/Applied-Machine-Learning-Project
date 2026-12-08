"""Feature engineering from the raw Kaggle Home Credit tables.

Produces work/features_train.parquet (with TARGET and a fixed `fold` column) and
work/features_test.parquet. Categorical columns are kept as strings so CatBoost can
use them natively (cat_features) instead of one-hot encoding.

Run:  python features.py
"""
import gc
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import RAW_DIR, TRAIN_FEAT, TEST_FEAT, ID_COL, TARGET, FOLD_COL, N_FOLDS, SEED

DAYS_NA = 365243  # sentinel for "not applicable" in DAYS_* columns


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read(name):
    df = pd.read_csv(RAW_DIR / f"{name}.csv")
    log(f"read {name}: {df.shape}")
    return df


def agg_numeric(df, by, prefix, aggs=("mean", "max", "min", "sum"), cols=None):
    cols = cols or [c for c in df.columns if c != by and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(by)[cols].agg(list(aggs))
    g.columns = [f"{prefix}_{c}_{a.upper()}" for c, a in g.columns]
    return g


def cat_fractions(df, by, col, prefix, top=None):
    """Share of each category value per group (top-N values only)."""
    vals = df[col].fillna("NA")
    if top:
        keep = vals.value_counts().index[:top]
        vals = vals.where(vals.isin(keep), "OTHER")
    d = pd.crosstab(df[by], vals, normalize="index")
    d.columns = [f"{prefix}_{col}_{str(v).replace(' ', '_')}_FRAC" for v in d.columns]
    return d


# ----------------------------------------------------------------------------- application
def application():
    tr, te = read("application_train"), read("application_test")
    df = pd.concat([tr, te], ignore_index=True)
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_NA).astype("int8")
    df.loc[df["DAYS_EMPLOYED"] == DAYS_NA, "DAYS_EMPLOYED"] = np.nan

    eps = 1e-9
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + eps)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + eps)
    df["PAYMENT_RATE"] = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + eps)
    df["CREDIT_TERM"] = df["AMT_CREDIT"] / (df["AMT_ANNUITY"] + eps)
    df["GOODS_CREDIT_RATIO"] = df["AMT_GOODS_PRICE"] / (df["AMT_CREDIT"] + eps)
    df["CREDIT_GOODS_DIFF"] = df["AMT_CREDIT"] - df["AMT_GOODS_PRICE"]
    df["EMPLOYED_BIRTH_RATIO"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
    df["INCOME_PER_CHILD"] = df["AMT_INCOME_TOTAL"] / (1 + df["CNT_CHILDREN"])
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["CAR_AGE_RATIO"] = df["OWN_CAR_AGE"] / df["AGE_YEARS"]
    df["PHONE_CHANGE_BIRTH_RATIO"] = df["DAYS_LAST_PHONE_CHANGE"] / df["DAYS_BIRTH"]
    df["REGISTRATION_BIRTH_RATIO"] = df["DAYS_REGISTRATION"] / df["DAYS_BIRTH"]
    df["ID_PUBLISH_BIRTH_RATIO"] = df["DAYS_ID_PUBLISH"] / df["DAYS_BIRTH"]

    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    df["EXT_MEAN"] = ext.mean(axis=1)
    df["EXT_STD"] = ext.std(axis=1)
    df["EXT_MIN"] = ext.min(axis=1)
    df["EXT_MAX"] = ext.max(axis=1)
    df["EXT_PROD"] = ext.prod(axis=1, min_count=3)
    df["EXT_NAN_CNT"] = ext.isna().sum(axis=1)
    df["EXT_WEIGHTED"] = df["EXT_SOURCE_1"].fillna(0) * 2 + df["EXT_SOURCE_2"].fillna(0) + df["EXT_SOURCE_3"].fillna(0) * 3
    df["EXT2_CREDIT"] = df["EXT_SOURCE_2"] * df["AMT_CREDIT"]

    docs = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    df["DOC_COUNT"] = df[docs].sum(axis=1)
    contact = ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"]
    df["CONTACT_COUNT"] = df[contact].sum(axis=1)
    df["APP_NAN_CNT"] = df.drop(columns=[TARGET]).isna().sum(axis=1)  # exclude TARGET (NaN for every test row)
    enq = [c for c in df.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    df["BUREAU_REQ_SUM"] = df[enq].sum(axis=1, min_count=1)

    # Group-relative income/credit (target-free, uses train+test features only)
    for key in ["ORGANIZATION_TYPE", "OCCUPATION_TYPE", "NAME_EDUCATION_TYPE"]:
        med = df.groupby(key)["AMT_INCOME_TOTAL"].transform("median")
        df[f"INCOME_REL_{key}"] = df["AMT_INCOME_TOTAL"] / med

    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna("NA").astype(str)
    log(f"application features: {df.shape}")
    return df


# ----------------------------------------------------------------------------- bureau
def bureau():
    bb = read("bureau_balance")
    bb["DPD_FLAG"] = bb["STATUS"].isin(["1", "2", "3", "4", "5"]).astype("int8")
    bb["DPD_SEVERE"] = bb["STATUS"].isin(["3", "4", "5"]).astype("int8")
    bb["CLOSED_FLAG"] = (bb["STATUS"] == "C").astype("int8")
    bb["UNK_FLAG"] = (bb["STATUS"] == "X").astype("int8")
    bb_recent = bb[bb["MONTHS_BALANCE"] >= -12]
    g = bb.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS_MIN=("MONTHS_BALANCE", "min"), BB_MONTHS_CNT=("MONTHS_BALANCE", "size"),
        BB_DPD_FRAC=("DPD_FLAG", "mean"), BB_DPD_SEVERE_FRAC=("DPD_SEVERE", "mean"),
        BB_CLOSED_FRAC=("CLOSED_FLAG", "mean"), BB_UNK_FRAC=("UNK_FLAG", "mean"))
    g["BB_DPD12_FRAC"] = bb_recent.groupby("SK_ID_BUREAU")["DPD_FLAG"].mean()
    del bb, bb_recent; gc.collect()

    b = read("bureau").merge(g, left_on="SK_ID_BUREAU", right_index=True, how="left")
    b["DEBT_CREDIT_RATIO"] = b["AMT_CREDIT_SUM_DEBT"] / (b["AMT_CREDIT_SUM"] + 1)
    b["OVERDUE_CREDIT_RATIO"] = b["AMT_CREDIT_SUM_OVERDUE"] / (b["AMT_CREDIT_SUM"] + 1)
    b["LIMIT_CREDIT_RATIO"] = b["AMT_CREDIT_SUM_LIMIT"] / (b["AMT_CREDIT_SUM"] + 1)
    b["ENDDATE_DIFF"] = b["DAYS_CREDIT_ENDDATE"] - b["DAYS_ENDDATE_FACT"]
    b["CREDIT_DURATION"] = b["DAYS_CREDIT_ENDDATE"] - b["DAYS_CREDIT"]
    b["IS_ACTIVE"] = (b["CREDIT_ACTIVE"] == "Active").astype("int8")
    b["HAS_OVERDUE"] = (b["CREDIT_DAY_OVERDUE"] > 0).astype("int8")

    num = [c for c in b.columns if c not in ("SK_ID_CURR", "SK_ID_BUREAU") and pd.api.types.is_numeric_dtype(b[c])]
    out = agg_numeric(b, "SK_ID_CURR", "BURO", ("mean", "max", "min", "sum"), num)
    out["BURO_COUNT"] = b.groupby("SK_ID_CURR").size()
    out = out.join(cat_fractions(b, "SK_ID_CURR", "CREDIT_ACTIVE", "BURO"))
    out = out.join(cat_fractions(b, "SK_ID_CURR", "CREDIT_TYPE", "BURO", top=6))
    key = ["DAYS_CREDIT", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "DEBT_CREDIT_RATIO",
           "CREDIT_DAY_OVERDUE", "AMT_CREDIT_SUM_OVERDUE", "BB_DPD_FRAC", "DAYS_CREDIT_ENDDATE"]
    for status, sub in (("ACTIVE", b[b["CREDIT_ACTIVE"] == "Active"]), ("CLOSED", b[b["CREDIT_ACTIVE"] == "Closed"])):
        a = agg_numeric(sub, "SK_ID_CURR", f"BURO_{status}", ("mean", "max", "sum"), key)
        a[f"BURO_{status}_COUNT"] = sub.groupby("SK_ID_CURR").size()
        out = out.join(a)
    rec = b[b["DAYS_CREDIT"] >= -730]
    out = out.join(agg_numeric(rec, "SK_ID_CURR", "BURO_2Y", ("mean", "sum"),
                               ["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "HAS_OVERDUE"]))
    out["BURO_2Y_COUNT"] = rec.groupby("SK_ID_CURR").size()
    log(f"bureau features: {out.shape}")
    return out


# ----------------------------------------------------------------------------- previous_application
def previous():
    p = read("previous_application")
    for c in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
        p.loc[p[c] == DAYS_NA, c] = np.nan
    p["APP_CREDIT_RATIO"] = p["AMT_APPLICATION"] / (p["AMT_CREDIT"] + 1)
    p["CREDIT_GOODS_RATIO"] = p["AMT_CREDIT"] / (p["AMT_GOODS_PRICE"] + 1)
    p["ANNUITY_CREDIT_RATIO"] = p["AMT_ANNUITY"] / (p["AMT_CREDIT"] + 1)
    p["DOWN_PAYMENT_RATIO"] = p["AMT_DOWN_PAYMENT"] / (p["AMT_CREDIT"] + 1)
    p["DUE_DIFF"] = p["DAYS_LAST_DUE_1ST_VERSION"] - p["DAYS_LAST_DUE"]
    p["APPROVED"] = (p["NAME_CONTRACT_STATUS"] == "Approved").astype("int8")
    p["REFUSED"] = (p["NAME_CONTRACT_STATUS"] == "Refused").astype("int8")

    num = ["AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT", "AMT_GOODS_PRICE",
           "HOUR_APPR_PROCESS_START", "RATE_DOWN_PAYMENT", "DAYS_DECISION", "CNT_PAYMENT",
           "DAYS_FIRST_DUE", "DAYS_LAST_DUE", "DAYS_TERMINATION", "SELLERPLACE_AREA",
           "APP_CREDIT_RATIO", "CREDIT_GOODS_RATIO", "ANNUITY_CREDIT_RATIO", "DOWN_PAYMENT_RATIO",
           "DUE_DIFF", "APPROVED", "REFUSED", "NFLAG_INSURED_ON_APPROVAL"]
    out = agg_numeric(p, "SK_ID_CURR", "PREV", ("mean", "max", "min"), num)
    out["PREV_COUNT"] = p.groupby("SK_ID_CURR").size()
    for col, top in [("NAME_CONTRACT_STATUS", None), ("NAME_CONTRACT_TYPE", None), ("NAME_YIELD_GROUP", None),
                     ("CODE_REJECT_REASON", 5), ("NAME_CLIENT_TYPE", None), ("PRODUCT_COMBINATION", 8)]:
        out = out.join(cat_fractions(p, "SK_ID_CURR", col, "PREV", top=top))
    key = ["AMT_CREDIT", "AMT_ANNUITY", "APP_CREDIT_RATIO", "DAYS_DECISION", "CNT_PAYMENT", "ANNUITY_CREDIT_RATIO"]
    for status, sub in (("APPROVED", p[p["APPROVED"] == 1]), ("REFUSED", p[p["REFUSED"] == 1])):
        a = agg_numeric(sub, "SK_ID_CURR", f"PREV_{status}", ("mean", "max", "min"), key)
        out = out.join(a)
    rec = p[p["DAYS_DECISION"] >= -365]
    out["PREV_1Y_COUNT"] = rec.groupby("SK_ID_CURR").size()
    out["PREV_1Y_REFUSED_FRAC"] = rec.groupby("SK_ID_CURR")["REFUSED"].mean()

    # Most recent application: raw categories kept as CatBoost cat_features
    last = p.sort_values("DAYS_DECISION").groupby("SK_ID_CURR").tail(1).set_index("SK_ID_CURR")
    last_cats = ["NAME_CONTRACT_STATUS", "NAME_CONTRACT_TYPE", "NAME_YIELD_GROUP", "PRODUCT_COMBINATION",
                 "CODE_REJECT_REASON", "NAME_PORTFOLIO", "CHANNEL_TYPE", "NAME_GOODS_CATEGORY"]
    for c in last_cats:
        out[f"PREV_LAST_{c}"] = last[c].astype(str)
    for c in ["AMT_CREDIT", "DAYS_DECISION", "CNT_PAYMENT", "APP_CREDIT_RATIO"]:
        out[f"PREV_LAST_{c}"] = last[c]
    log(f"previous features: {out.shape}")
    return out


# ----------------------------------------------------------------------------- POS_CASH
def pos_cash():
    pc = read("POS_CASH_balance")
    pc["DPD_FLAG"] = (pc["SK_DPD"] > 0).astype("int8")
    pc["COMPLETED"] = (pc["NAME_CONTRACT_STATUS"] == "Completed").astype("int8")
    out = agg_numeric(pc, "SK_ID_CURR", "POS", ("mean", "max"),
                      ["MONTHS_BALANCE", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE", "SK_DPD", "SK_DPD_DEF", "DPD_FLAG"])
    out["POS_COUNT"] = pc.groupby("SK_ID_CURR").size()
    out["POS_NLOANS"] = pc.groupby("SK_ID_CURR")["SK_ID_PREV"].nunique()
    out["POS_COMPLETED_FRAC"] = pc.groupby("SK_ID_CURR")["COMPLETED"].mean()
    latest = pc.sort_values("MONTHS_BALANCE").groupby("SK_ID_PREV").tail(1)
    out = out.join(agg_numeric(latest, "SK_ID_CURR", "POS_LATEST", ("mean", "sum"),
                               ["CNT_INSTALMENT_FUTURE", "SK_DPD", "COMPLETED"]))
    rec = pc[pc["MONTHS_BALANCE"] >= -12]
    out["POS_12M_DPD_FRAC"] = rec.groupby("SK_ID_CURR")["DPD_FLAG"].mean()
    log(f"pos features: {out.shape}")
    return out


# ----------------------------------------------------------------------------- installments
def installments():
    ins = read("installments_payments")
    ins["PAYMENT_PERC"] = ins["AMT_PAYMENT"] / (ins["AMT_INSTALMENT"] + 1)
    ins["PAYMENT_DIFF"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
    ins["DPD"] = (ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]).clip(lower=0)
    ins["DBD"] = (ins["DAYS_INSTALMENT"] - ins["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    ins["LATE"] = (ins["DPD"] > 0).astype("int8")
    ins["LATE30"] = (ins["DPD"] > 30).astype("int8")
    ins["UNDERPAID"] = (ins["PAYMENT_DIFF"] > 1).astype("int8")
    cols = ["NUM_INSTALMENT_VERSION", "DPD", "DBD", "PAYMENT_PERC", "PAYMENT_DIFF", "AMT_INSTALMENT",
            "AMT_PAYMENT", "DAYS_ENTRY_PAYMENT", "LATE", "LATE30", "UNDERPAID"]
    out = agg_numeric(ins, "SK_ID_CURR", "INS", ("mean", "max", "sum"), cols)
    out["INS_COUNT"] = ins.groupby("SK_ID_CURR").size()
    for days in (365, 730):
        rec = ins[ins["DAYS_INSTALMENT"] >= -days]
        out = out.join(agg_numeric(rec, "SK_ID_CURR", f"INS_{days}D", ("mean", "max"),
                                   ["DPD", "PAYMENT_PERC", "PAYMENT_DIFF", "LATE", "UNDERPAID"]))
    log(f"installments features: {out.shape}")
    return out


# ----------------------------------------------------------------------------- credit card
def credit_card():
    cc = read("credit_card_balance")
    cc["UTIL"] = cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    cc["PAY_MIN_RATIO"] = cc["AMT_PAYMENT_CURRENT"] / cc["AMT_INST_MIN_REGULARITY"].replace(0, np.nan)
    cc["DPD_FLAG"] = (cc["SK_DPD"] > 0).astype("int8")
    cols = ["AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_CURRENT", "AMT_DRAWINGS_ATM_CURRENT",
            "AMT_PAYMENT_CURRENT", "AMT_TOTAL_RECEIVABLE", "CNT_DRAWINGS_CURRENT", "CNT_DRAWINGS_ATM_CURRENT",
            "SK_DPD", "SK_DPD_DEF", "UTIL", "PAY_MIN_RATIO", "DPD_FLAG", "MONTHS_BALANCE"]
    out = agg_numeric(cc, "SK_ID_CURR", "CC", ("mean", "max", "min"), cols)
    out["CC_COUNT"] = cc.groupby("SK_ID_CURR").size()
    rec = cc[cc["MONTHS_BALANCE"] >= -6]
    out = out.join(agg_numeric(rec, "SK_ID_CURR", "CC_6M", ("mean", "max"), ["UTIL", "AMT_BALANCE", "DPD_FLAG"]))
    log(f"credit card features: {out.shape}")
    return out


def main():
    t0 = time.time()
    df = application()
    for fn in (bureau, previous, pos_cash, installments, credit_card):
        df = df.merge(fn(), left_on=ID_COL, right_index=True, how="left")
        gc.collect()

    # Cross-table features
    df["BURO_DEBT_INCOME"] = df["BURO_ACTIVE_AMT_CREDIT_SUM_DEBT_SUM"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["TOTAL_ANNUITY_INCOME"] = (df["AMT_ANNUITY"].fillna(0) + df["PREV_APPROVED_AMT_ANNUITY_MEAN"].fillna(0)) / (df["AMT_INCOME_TOTAL"] + 1)
    df["HISTORY_RECORDS"] = df[["BURO_COUNT", "PREV_COUNT", "POS_COUNT", "INS_COUNT", "CC_COUNT"]].fillna(0).sum(axis=1)

    df = df.replace([np.inf, -np.inf], np.nan)
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    for c in cat_cols:
        df[c] = df[c].fillna("NA").astype(str)
    num_cols = [c for c in df.columns if c not in cat_cols and c not in (ID_COL, TARGET)]
    df[num_cols] = df[num_cols].astype("float32")
    # drop constant columns
    const = [c for c in num_cols if df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=const)
    log(f"dropped {len(const)} constant columns")

    train = df[df[TARGET].notna()].copy()
    test = df[df[TARGET].isna()].drop(columns=[TARGET]).copy()
    train[TARGET] = train[TARGET].astype("int8")
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    train[FOLD_COL] = -1
    for k, (_, va) in enumerate(skf.split(train, train[TARGET])):
        train.iloc[va, train.columns.get_loc(FOLD_COL)] = k
    train[FOLD_COL] = train[FOLD_COL].astype("int8")

    train.reset_index(drop=True).to_parquet(TRAIN_FEAT, index=False)
    test.reset_index(drop=True).to_parquet(TEST_FEAT, index=False)
    log(f"saved train {train.shape}, test {test.shape}; {len(cat_cols)} categorical; {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
