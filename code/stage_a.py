"""
Stage A - clean each table and add row-level columns.
Adapted from ONODERA's py/000.py (2nd place, Home Credit Default Risk).

Changes vs. his code (all documented in the report):
  * raw previous_application.csv instead of his prev_new_v4 file (not public)
  * his future_application table (p==7, also built from a private file) is skipped
  * row-by-row loops replaced by vectorised code (same numbers, much faster)
  * pandas-3 fixes (no chained `inplace` replaces) and float32 storage to save memory
  * output = Parquet tables in WORK_DIR/data instead of pickles

Each function skips its work if the output already exists (overwrite=False).
"""
import gc
from itertools import combinations

import numpy as np
import pandas as pd

from common import (read_csv, save_table, table_exists, downcast, replace_inf,
                    add_cols, add_group_diff, timer, mem_mb)

COL_APP_MONEY = ["app_AMT_INCOME_TOTAL", "app_AMT_CREDIT", "app_AMT_ANNUITY", "app_AMT_GOODS_PRICE"]
COL_APP_DAY = ["app_DAYS_BIRTH", "app_DAYS_EMPLOYED", "app_DAYS_REGISTRATION",
               "app_DAYS_ID_PUBLISH", "app_DAYS_LAST_PHONE_CHANGE"]


def _report(name, df):
    print(f"    {name}: {df.shape[0]:,} rows x {df.shape[1]:,} columns, {mem_mb(df):,.0f} MB in memory")


def get_trte():
    """Current-application columns (prefixed app_) for train + test, used for comparisons."""
    usecols = ["SK_ID_CURR", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
               "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
               "DAYS_LAST_PHONE_CHANGE"]
    rename = {c: f"app_{c}" for c in usecols if c != "SK_ID_CURR"}
    trte = pd.concat([read_csv("application_train", usecols=usecols),
                      read_csv("application_test", usecols=usecols)], ignore_index=True)
    return trte.rename(columns=rename)


# =============================================================================
# 0. application_train / application_test
# =============================================================================
def _app_features(df):
    df["CODE_GENDER"] = 1 - (df["CODE_GENDER"] == "F") * 1      # 4 'XNA' become 'M'
    df["FLAG_OWN_CAR"] = (df["FLAG_OWN_CAR"] == "Y") * 1
    df["FLAG_OWN_REALTY"] = (df["FLAG_OWN_REALTY"] == "Y") * 1
    df["EMERGENCYSTATE_MODE"] = (df["EMERGENCYSTATE_MODE"] == "Yes") * 1

    new = {}
    new["AMT_CREDIT-d-AMT_INCOME_TOTAL"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    new["AMT_ANNUITY-d-AMT_INCOME_TOTAL"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    new["AMT_GOODS_PRICE-d-AMT_INCOME_TOTAL"] = df["AMT_GOODS_PRICE"] / df["AMT_INCOME_TOTAL"]
    new["AMT_CREDIT-d-AMT_ANNUITY"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"]          # months to pay
    new["AMT_GOODS_PRICE-d-AMT_ANNUITY"] = df["AMT_GOODS_PRICE"] / df["AMT_ANNUITY"]
    new["AMT_GOODS_PRICE-d-AMT_CREDIT"] = df["AMT_GOODS_PRICE"] / df["AMT_CREDIT"]
    new["AMT_GOODS_PRICE-m-AMT_CREDIT"] = df["AMT_GOODS_PRICE"] - df["AMT_CREDIT"]
    new["AMT_GOODS_PRICE-m-AMT_CREDIT-d-AMT_INCOME_TOTAL"] = new["AMT_GOODS_PRICE-m-AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    new["age_finish_payment"] = df["DAYS_BIRTH"].abs() + new["AMT_CREDIT-d-AMT_ANNUITY"] * 30
    df = pd.concat([df, pd.DataFrame(new)], axis=1)

    df.loc[df["DAYS_EMPLOYED"] == 365243, "DAYS_EMPLOYED"] = np.nan

    new = {}
    pairs = [("DAYS_EMPLOYED", "DAYS_BIRTH"), ("DAYS_REGISTRATION", "DAYS_BIRTH"),
             ("DAYS_ID_PUBLISH", "DAYS_BIRTH"), ("DAYS_LAST_PHONE_CHANGE", "DAYS_BIRTH"),
             ("DAYS_REGISTRATION", "DAYS_EMPLOYED"), ("DAYS_ID_PUBLISH", "DAYS_EMPLOYED"),
             ("DAYS_LAST_PHONE_CHANGE", "DAYS_EMPLOYED"), ("DAYS_ID_PUBLISH", "DAYS_REGISTRATION"),
             ("DAYS_LAST_PHONE_CHANGE", "DAYS_REGISTRATION"), ("DAYS_LAST_PHONE_CHANGE", "DAYS_ID_PUBLISH")]
    col = []
    for a, b in pairs:
        new[f"{a}-m-{b}"] = df[a] - df[b]
        col.append(f"{a}-m-{b}")
    for i, j in combinations(col, 2):
        new[f"{i}-d-{j}"] = new[i] / new[j]
    for a, b in pairs:
        new[f"{a}-d-{b}"] = df[a] / df[b]

    new["OWN_CAR_AGE-d-DAYS_BIRTH"] = (df["OWN_CAR_AGE"] * (-365)) / df["DAYS_BIRTH"]
    new["OWN_CAR_AGE-m-DAYS_BIRTH"] = df["DAYS_BIRTH"] + (df["OWN_CAR_AGE"] * 365)
    new["OWN_CAR_AGE-d-DAYS_EMPLOYED"] = df["OWN_CAR_AGE"] / df["DAYS_EMPLOYED"]
    new["OWN_CAR_AGE-m-DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"] + (df["OWN_CAR_AGE"] * 365)

    cnt_adults = df["CNT_FAM_MEMBERS"] - df["CNT_CHILDREN"]
    new["cnt_adults"] = cnt_adults
    new["CNT_CHILDREN-d-CNT_FAM_MEMBERS"] = df["CNT_CHILDREN"] / df["CNT_FAM_MEMBERS"]
    new["income_per_adult"] = df["AMT_INCOME_TOTAL"] / cnt_adults
    for c in ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]:
        new[f"{c}-d-CNT_CHILDREN"] = df[c] / (df["CNT_CHILDREN"] + 0.000001)
    for c in ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]:
        new[f"{c}-d-cnt_adults"] = df[c] / cnt_adults
    for c in ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]:
        new[f"{c}-d-CNT_FAM_MEMBERS"] = df[c] / df["CNT_FAM_MEMBERS"]

    # EXT_SOURCE combinations
    ext = df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    new["EXT_SOURCES_prod"] = df["EXT_SOURCE_1"] * df["EXT_SOURCE_2"] * df["EXT_SOURCE_3"]
    s = ext.sum(axis=1)
    new["EXT_SOURCES_sum"] = s.fillna(s.mean())
    m = ext.mean(axis=1)
    new["EXT_SOURCES_mean"] = m.fillna(m.mean())
    sd = ext.std(axis=1)
    new["EXT_SOURCES_std"] = sd.fillna(sd.mean())
    new["EXT_SOURCES_1-2-3"] = df["EXT_SOURCE_1"] - df["EXT_SOURCE_2"] - df["EXT_SOURCE_3"]
    new["EXT_SOURCES_2-1-3"] = df["EXT_SOURCE_2"] - df["EXT_SOURCE_1"] - df["EXT_SOURCE_3"]
    new["EXT_SOURCES_1-2"] = df["EXT_SOURCE_1"] - df["EXT_SOURCE_2"]
    new["EXT_SOURCES_2-3"] = df["EXT_SOURCE_2"] - df["EXT_SOURCE_3"]
    new["EXT_SOURCES_1-3"] = df["EXT_SOURCE_1"] - df["EXT_SOURCE_3"]

    # public-kernel features
    new["DAYS_EMPLOYED_PERC"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    new["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
    new["PAYMENT_RATE"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]

    docs = [c for c in df.columns if "FLAG_DOC" in c]
    live = [c for c in df.columns if ("FLAG_" in c) and ("FLAG_DOC" not in c) and ("_FLAG_" not in c)]
    inc_by_org = df.groupby("ORGANIZATION_TYPE")["AMT_INCOME_TOTAL"].median()
    new["alldocs_kurt"] = df[docs].kurtosis(axis=1)
    new["alldocs_skew"] = df[docs].skew(axis=1)
    new["alldocs_mean"] = df[docs].mean(axis=1)
    new["alldocs_sum"] = df[docs].sum(axis=1)
    new["alldocs_std"] = df[docs].std(axis=1)
    new["NEW_LIVE_IND_SUM"] = df[live].sum(axis=1)
    new["NEW_INC_PER_CHLD"] = df["AMT_INCOME_TOTAL"] / (1 + df["CNT_CHILDREN"])
    new["NEW_INC_BY_ORG"] = df["ORGANIZATION_TYPE"].map(inc_by_org).astype(float)
    new["NEW_ANNUITY_TO_INCOME_RATIO"] = df["AMT_ANNUITY"] / (1 + df["AMT_INCOME_TOTAL"])
    new["NEW_CAR_TO_BIRTH_RATIO"] = df["OWN_CAR_AGE"] / df["DAYS_BIRTH"]
    new["NEW_CAR_TO_EMPLOY_RATIO"] = df["OWN_CAR_AGE"] / df["DAYS_EMPLOYED"]
    new["NEW_PHONE_TO_BIRTH_RATIO"] = df["DAYS_LAST_PHONE_CHANGE"] / df["DAYS_BIRTH"]
    new["NEW_PHONE_TO_EMPLOYED_RATIO"] = df["DAYS_LAST_PHONE_CHANGE"] / df["DAYS_EMPLOYED"]

    # building summaries (Maxwell features)
    bdg_avg = df.filter(regex="_AVG$").columns
    bdg_mode = df.filter(regex="_MODE$").columns
    bdg_medi = df.filter(regex="_MEDI$").columns[:len(bdg_avg)]
    for tag, cols in [("avg", bdg_avg), ("mode", bdg_mode), ("medi", bdg_medi)]:
        num = df[cols].select_dtypes("number")   # *_MODE contains a few text columns
        new[f"building_score_{tag}_mean"] = num.mean(axis=1)
        new[f"building_score_{tag}_std"] = num.std(axis=1)
        new[f"building_score_{tag}_sum"] = num.sum(axis=1)
    new["maxwell_feature_1"] = (df["EXT_SOURCE_1"] * df["EXT_SOURCE_3"]) ** (1 / 2)

    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    df = replace_inf(df)
    return df


def prep_application(overwrite=False):
    if not overwrite and all(table_exists(n) for n in ["train", "test", "label", "sub"]):
        print("application: already done, skipping")
        return
    with timer("application"):
        df = _app_features(read_csv("application_train"))
        save_table(df[["TARGET"]], "label")
        df = downcast(df, exclude=["TARGET"])
        _report("train", df)
        save_table(df, "train")
        del df; gc.collect()

        df = _app_features(read_csv("application_test"))
        save_table(df[["SK_ID_CURR"]], "sub")
        df = downcast(df)
        _report("test", df)
        save_table(df, "test")
        del df; gc.collect()


# =============================================================================
# 1. previous_application
# =============================================================================
PREV_DIFF_COLS = [
    "total_debt", "AMT_CREDIT-d-total_debt", "AMT_GOODS_PRICE-d-total_debt", "AMT_GOODS_PRICE-d-AMT_CREDIT",
    "AMT_ANNUITY-d-app_AMT_INCOME_TOTAL", "AMT_APPLICATION-d-app_AMT_INCOME_TOTAL",
    "AMT_CREDIT-d-app_AMT_INCOME_TOTAL", "AMT_GOODS_PRICE-d-app_AMT_INCOME_TOTAL",
    "AMT_ANNUITY-d-app_AMT_CREDIT", "AMT_APPLICATION-d-app_AMT_CREDIT",
    "AMT_CREDIT-d-app_AMT_CREDIT", "AMT_GOODS_PRICE-d-app_AMT_CREDIT",
    "AMT_ANNUITY-d-app_AMT_ANNUITY", "AMT_APPLICATION-d-app_AMT_ANNUITY",
    "AMT_CREDIT-d-app_AMT_ANNUITY", "AMT_GOODS_PRICE-d-app_AMT_ANNUITY",
    "AMT_ANNUITY-d-app_AMT_GOODS_PRICE", "AMT_APPLICATION-d-app_AMT_GOODS_PRICE",
    "AMT_CREDIT-d-app_AMT_GOODS_PRICE", "AMT_GOODS_PRICE-d-app_AMT_GOODS_PRICE",
    "AMT_ANNUITY-m-app_AMT_INCOME_TOTAL", "AMT_APPLICATION-m-app_AMT_INCOME_TOTAL",
    "AMT_CREDIT-m-app_AMT_INCOME_TOTAL", "AMT_GOODS_PRICE-m-app_AMT_INCOME_TOTAL",
    "AMT_ANNUITY-m-app_AMT_CREDIT", "AMT_APPLICATION-m-app_AMT_CREDIT",
    "AMT_CREDIT-m-app_AMT_CREDIT", "AMT_GOODS_PRICE-m-app_AMT_CREDIT",
    "AMT_ANNUITY-m-app_AMT_CREDIT-d-app_AMT_INCOME_TOTAL", "AMT_APPLICATION-m-app_AMT_CREDIT-d-app_AMT_INCOME_TOTAL",
    "AMT_CREDIT-m-app_AMT_CREDIT-d-app_AMT_INCOME_TOTAL", "AMT_GOODS_PRICE-m-app_AMT_CREDIT-d-app_AMT_INCOME_TOTAL",
    "AMT_ANNUITY-m-app_AMT_ANNUITY", "AMT_APPLICATION-m-app_AMT_ANNUITY",
    "AMT_CREDIT-m-app_AMT_ANNUITY", "AMT_GOODS_PRICE-m-app_AMT_ANNUITY",
    "AMT_ANNUITY-m-app_AMT_ANNUITY-d-app_AMT_INCOME_TOTAL", "AMT_APPLICATION-m-app_AMT_ANNUITY-d-app_AMT_INCOME_TOTAL",
    "AMT_CREDIT-m-app_AMT_ANNUITY-d-app_AMT_INCOME_TOTAL", "AMT_GOODS_PRICE-m-app_AMT_ANNUITY-d-app_AMT_INCOME_TOTAL",
    "AMT_ANNUITY-m-app_AMT_GOODS_PRICE", "AMT_APPLICATION-m-app_AMT_GOODS_PRICE",
    "AMT_CREDIT-m-app_AMT_GOODS_PRICE", "AMT_GOODS_PRICE-m-app_AMT_GOODS_PRICE",
    "AMT_ANNUITY-m-app_AMT_GOODS_PRICE-d-app_AMT_INCOME_TOTAL", "AMT_APPLICATION-m-app_AMT_GOODS_PRICE-d-app_AMT_INCOME_TOTAL",
    "AMT_CREDIT-m-app_AMT_GOODS_PRICE-d-app_AMT_INCOME_TOTAL", "AMT_GOODS_PRICE-m-app_AMT_GOODS_PRICE-d-app_AMT_INCOME_TOTAL",
    "nejumi",
]


def _nejumi_rate(annuity, credit, cnt, init_rate=0.9, n_iter=500):
    """Interest rate per payment of each previous loan, solved by fixed-point iteration
    (the per-loan rate from his 000.py; works on the raw file)."""
    a = (annuity / credit).to_numpy(dtype=np.float64, na_value=np.nan)
    n = cnt.to_numpy(dtype=np.float64, na_value=np.nan)
    with np.errstate(all="ignore"):
        r = a * ((1 + init_rate) ** n - 1) / ((1 + init_rate) ** n)
        for _ in range(n_iter):
            r = a * ((1 + r) ** n - 1) / ((1 + r) ** n)
    return r


def prep_previous_application(overwrite=False):
    if not overwrite and table_exists("previous_application"):
        print("previous_application: already done, skipping")
        return
    with timer("previous_application"):
        df = pd.merge(read_csv("previous_application"), get_trte(), on="SK_ID_CURR", how="left")

        # cleaning (his prep_prev)
        for c in ["AMT_APPLICATION", "AMT_CREDIT", "CNT_PAYMENT"]:
            df[c] = df[c].replace(0, np.nan)
        for c in ["AMT_DOWN_PAYMENT", "RATE_DOWN_PAYMENT"]:
            df[c] = df[c].fillna(0)
            df.loc[df["NAME_CONTRACT_STATUS"] != "Approved", c] = np.nan
        df["FLAG_LAST_APPL_PER_CONTRACT"] = (df["FLAG_LAST_APPL_PER_CONTRACT"] == "Y") * 1

        # day columns
        for c in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
                  "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
            df.loc[df[c] == 365243, c] = np.nan
        new = {}
        new["days_fdue-m-fdrw"] = df["DAYS_FIRST_DUE"] - df["DAYS_FIRST_DRAWING"]
        new["days_ldue1-m-fdrw"] = df["DAYS_LAST_DUE_1ST_VERSION"] - df["DAYS_FIRST_DRAWING"]
        new["days_ldue-m-fdrw"] = df["DAYS_LAST_DUE"] - df["DAYS_FIRST_DRAWING"]
        new["days_trm-m-fdrw"] = df["DAYS_TERMINATION"] - df["DAYS_FIRST_DRAWING"]
        new["days_ldue1-m-fdue"] = df["DAYS_LAST_DUE_1ST_VERSION"] - df["DAYS_FIRST_DUE"]
        new["days_ldue-m-fdue"] = df["DAYS_LAST_DUE"] - df["DAYS_FIRST_DUE"]
        new["days_trm-m-fdue"] = df["DAYS_TERMINATION"] - df["DAYS_FIRST_DUE"]
        new["days_ldue-m-ldue1"] = df["DAYS_LAST_DUE"] - df["DAYS_LAST_DUE_1ST_VERSION"]
        new["days_trm-m-ldue1"] = df["DAYS_TERMINATION"] - df["DAYS_LAST_DUE_1ST_VERSION"]
        new["days_trm-m-ldue"] = df["DAYS_TERMINATION"] - df["DAYS_LAST_DUE"]

        # money
        total_debt = df["AMT_ANNUITY"] * df["CNT_PAYMENT"]
        new["total_debt"] = total_debt
        new["AMT_CREDIT-d-total_debt"] = df["AMT_CREDIT"] / total_debt
        new["AMT_GOODS_PRICE-d-total_debt"] = df["AMT_GOODS_PRICE"] / total_debt
        new["AMT_GOODS_PRICE-d-AMT_CREDIT"] = df["AMT_GOODS_PRICE"] / df["AMT_CREDIT"]

        # previous amounts vs. current application (44 columns, same order as his code)
        amts = ["AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT", "AMT_GOODS_PRICE"]
        inc = df["app_AMT_INCOME_TOTAL"]
        for c in amts:
            new[f"{c}-d-app_AMT_INCOME_TOTAL"] = df[c] / inc
        for c in amts:
            new[f"{c}-m-app_AMT_INCOME_TOTAL"] = df[c] - inc
        for ref in ["app_AMT_CREDIT", "app_AMT_ANNUITY", "app_AMT_GOODS_PRICE"]:
            for c in amts:
                new[f"{c}-d-{ref}"] = df[c] / df[ref]
            for c in amts:
                new[f"{c}-m-{ref}"] = df[c] - df[ref]
            for c in amts:
                new[f"{c}-m-{ref}-d-app_AMT_INCOME_TOTAL"] = (df[c] - df[ref]) / inc

        new["nejumi"] = _nejumi_rate(df["AMT_ANNUITY"], df["AMT_CREDIT"], df["CNT_PAYMENT"])
        add_cols(df, new)
        del new; gc.collect()

        # trend vs. the applicant's previous application (sorted by decision date)
        df = df.sort_values(["SK_ID_CURR", "DAYS_DECISION"], kind="mergesort").reset_index(drop=True)
        df, _ = add_group_diff(df, "SK_ID_CURR", PREV_DIFF_COLS)
        df = downcast(df)                                   # float64 no longer needed

        # previous dates vs. current-application life dates
        new = {}
        for c1 in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
                   "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
            for c2 in COL_APP_DAY:
                new[f"{c1}-m-{c2}"] = df[c1] - df[c2]
                new[f"{c1}-d-{c2}"] = df[c1] / df[c2]
        add_cols(df, new, dtype=np.float32)
        del new; gc.collect()

        # payments made / remaining (python min() semantics kept for NaN)
        a = np.ceil(df["DAYS_FIRST_DUE"].to_numpy(dtype=np.float64, na_value=np.nan) / -30)
        b = df["CNT_PAYMENT"].to_numpy(dtype=np.float64, na_value=np.nan)
        cnt_paid = np.where(b < a, b, a)
        annuity = df["AMT_ANNUITY"].to_numpy(dtype=np.float64, na_value=np.nan)
        cnt_unpaid = b - cnt_paid
        new = {}
        new["cnt_paid"] = cnt_paid
        new["cnt_paid_ratio"] = cnt_paid / b
        new["cnt_unpaid"] = cnt_unpaid
        new["amt_paid"] = annuity * cnt_paid
        new["amt_unpaid"] = df["total_debt"].to_numpy() - new["amt_paid"]
        new["active"] = (cnt_unpaid > 0) * 1
        new["completed"] = (cnt_unpaid == 0) * 1
        add_cols(df, new, dtype=np.float32)
        del new; gc.collect()

        # monthly payment schedule: future_payment_1m ... and past_payment_1m ...
        sched = {}
        for prefix, start in [("future_payment", cnt_unpaid), ("past_payment", cnt_paid)]:
            tmp = start.copy()
            for i in range(int(np.nanmax(tmp))):
                v = np.minimum(tmp, 1) * annuity
                v[v == 0] = np.nan
                sched[f"{prefix}_{i + 1}m"] = v.astype(np.float32)
                tmp = np.maximum(tmp - 1, 0)
        add_cols(df, sched)
        del sched; gc.collect()

        add_cols(df, {"APP_CREDIT_PERC": df["AMT_APPLICATION"] / df["AMT_CREDIT"]})
        df = replace_inf(downcast(df))
        _report("previous_application", df)
        save_table(df, "previous_application")
        del df; gc.collect()


# =============================================================================
# 2. POS_CASH_balance
# =============================================================================
def prep_pos(overwrite=False):
    if not overwrite and table_exists("POS_CASH_balance"):
        print("POS_CASH_balance: already done, skipping")
        return
    with timer("POS_CASH_balance"):
        df = read_csv("POS_CASH_balance")
        df = df[df["NAME_CONTRACT_STATUS"] != "Signed"]                     # drop 'Signed' rows
        z = (df["NAME_CONTRACT_STATUS"] == "Completed") & (df["CNT_INSTALMENT_FUTURE"] != 0)
        df.loc[z, "NAME_CONTRACT_STATUS"] = "Active"                         # 'zombie' completed
        z = (df["CNT_INSTALMENT_FUTURE"] == 0) & (df["NAME_CONTRACT_STATUS"] == "Active")
        df.loc[z, "NAME_CONTRACT_STATUS"] = "Completed"
        # keep a single 'Completed' row per loan (the earliest month with 0 left)
        df_0 = df[df["CNT_INSTALMENT_FUTURE"] == 0].copy()
        df_1 = df[df["CNT_INSTALMENT_FUTURE"] > 0]
        df_0["NAME_CONTRACT_STATUS"] = "Completed"
        df_0 = df_0.sort_values(["SK_ID_PREV", "MONTHS_BALANCE"], ascending=[True, False], kind="mergesort")
        df_0 = df_0.drop_duplicates("SK_ID_PREV", keep="last")
        df = pd.concat([df_0, df_1], ignore_index=True)
        del df_0, df_1; gc.collect()

        df["CNT_INSTALMENT-m-CNT_INSTALMENT_FUTURE"] = df["CNT_INSTALMENT"] - df["CNT_INSTALMENT_FUTURE"]
        df["CNT_INSTALMENT_FUTURE-d-CNT_INSTALMENT"] = df["CNT_INSTALMENT_FUTURE"] / df["CNT_INSTALMENT"]

        df = df.sort_values(["SK_ID_PREV", "MONTHS_BALANCE"], kind="mergesort").reset_index(drop=True)
        df, _ = add_group_diff(df, "SK_ID_PREV", ["CNT_INSTALMENT_FUTURE", "SK_DPD", "SK_DPD_DEF"])
        df["SK_DPD-m-SK_DPD_DEF"] = df["SK_DPD"] - df["SK_DPD_DEF"]

        df = replace_inf(downcast(df))
        _report("POS_CASH_balance", df)
        save_table(df, "POS_CASH_balance")
        del df; gc.collect()


# =============================================================================
# 3. installments_payments (+ late-only and on-time-only versions)
# =============================================================================
def prep_installments(overwrite=False):
    names = ["installments_payments", "installments_payments_delay", "installments_payments_notdelay"]
    if not overwrite and all(table_exists(n) for n in names):
        print("installments_payments: already done, skipping")
        return
    with timer("installments_payments"):
        df = read_csv("installments_payments")
        df = pd.merge(df, get_trte(), on="SK_ID_CURR", how="left")
        prev = read_csv("previous_application", usecols=["SK_ID_PREV", "CNT_PAYMENT", "AMT_ANNUITY"])
        prev["CNT_PAYMENT"] = prev["CNT_PAYMENT"].replace(0, np.nan)
        df = pd.merge(df, prev, on="SK_ID_PREV", how="left")
        del prev; gc.collect()

        new = {}
        new["month"] = np.floor(df["DAYS_ENTRY_PAYMENT"] / 30)
        for c in COL_APP_DAY:
            new[f"DAYS_ENTRY_PAYMENT-m-{c}"] = df["DAYS_ENTRY_PAYMENT"] - df[c]
        for c in COL_APP_MONEY:
            new[f"AMT_PAYMENT-d-{c}"] = df["AMT_PAYMENT"] / df[c]
        new["NUM_INSTALMENT_ratio"] = df["NUM_INSTALMENT_NUMBER"] / df["CNT_PAYMENT"]
        new["AMT_PAYMENT-d-AMT_ANNUITY"] = df["AMT_PAYMENT"] / df["AMT_ANNUITY"]

        delay = df["DAYS_ENTRY_PAYMENT"] - df["DAYS_INSTALMENT"]
        amt_ratio = df["AMT_PAYMENT"] / df["AMT_INSTALMENT"]
        new["days_delayed_payment"] = delay
        new["amt_ratio"] = amt_ratio
        new["amt_delta"] = df["AMT_INSTALMENT"] - df["AMT_PAYMENT"]
        new["days_weighted_delay"] = amt_ratio * delay
        d = delay.to_numpy(dtype=np.float64, na_value=np.nan)
        new["DPD"] = np.where(d > 0, d, 0)            # missing payment date -> 0 (as in his code)
        new["DBD"] = np.where(-d > 0, -d, 0)
        decay = 0.0003                                 # time weight per day
        new["days_weighted_delay_tsw3"] = new["days_weighted_delay"] * (1 + (df["DAYS_ENTRY_PAYMENT"] * decay))
        add_cols(df, new, dtype=np.float32)
        del new, delay, amt_ratio, d; gc.collect()

        df = downcast(df)
        df = replace_inf(df)
        _report("installments_payments", df)
        save_table(df, "installments_payments")

        late = df["days_delayed_payment"] > 0
        save_table(df.loc[late].reset_index(drop=True), "installments_payments_delay")
        save_table(df.loc[df["days_delayed_payment"] <= 0].reset_index(drop=True),
                   "installments_payments_notdelay")
        print(f"    late payments: {late.sum():,} rows, on-time: {(df['days_delayed_payment'] <= 0).sum():,} rows")
        del df, late; gc.collect()


# =============================================================================
# 4. credit_card_balance
# =============================================================================
CC_DIFF_COLS = [
    "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT",
    "AMT_DRAWINGS_OTHER_CURRENT", "AMT_DRAWINGS_POS_CURRENT", "AMT_INST_MIN_REGULARITY",
    "AMT_PAYMENT_CURRENT", "AMT_PAYMENT_TOTAL_CURRENT", "AMT_RECEIVABLE_PRINCIPAL", "AMT_RECIVABLE",
    "AMT_TOTAL_RECEIVABLE", "CNT_DRAWINGS_ATM_CURRENT", "CNT_DRAWINGS_CURRENT",
    "CNT_DRAWINGS_OTHER_CURRENT", "CNT_DRAWINGS_POS_CURRENT", "CNT_INSTALMENT_MATURE_CUM",
    "SK_DPD", "SK_DPD_DEF", "AMT_BALANCE-d-app_AMT_INCOME_TOTAL", "AMT_BALANCE-d-app_AMT_CREDIT",
    "AMT_BALANCE-d-app_AMT_ANNUITY", "AMT_BALANCE-d-app_AMT_GOODS_PRICE",
    "AMT_DRAWINGS_CURRENT-d-app_AMT_INCOME_TOTAL", "AMT_DRAWINGS_CURRENT-d-app_AMT_CREDIT",
    "AMT_DRAWINGS_CURRENT-d-app_AMT_ANNUITY", "AMT_DRAWINGS_CURRENT-d-app_AMT_GOODS_PRICE",
    "AMT_BALANCE-d-AMT_CREDIT_LIMIT_ACTUAL", "AMT_BALANCE-d-AMT_DRAWINGS_CURRENT",
    "AMT_DRAWINGS_CURRENT-d-AMT_CREDIT_LIMIT_ACTUAL", "AMT_TOTAL_RECEIVABLE-m-AMT_RECEIVABLE_PRINCIPAL",
    "AMT_RECEIVABLE_PRINCIPAL-d-AMT_TOTAL_RECEIVABLE",
]


def prep_credit_card(overwrite=False):
    if not overwrite and table_exists("credit_card_balance"):
        print("credit_card_balance: already done, skipping")
        return
    with timer("credit_card_balance"):
        df = pd.merge(read_csv("credit_card_balance"), get_trte(), on="SK_ID_CURR", how="left")
        df[COL_APP_DAY] = df[COL_APP_DAY] / 30        # days -> months

        new = {}
        for c in ["AMT_BALANCE", "AMT_DRAWINGS_CURRENT"]:
            for ref in COL_APP_MONEY:
                new[f"{c}-d-{ref}"] = df[c] / df[ref]
        for c in COL_APP_DAY:
            new[f"MONTHS_BALANCE-m-{c}"] = df["MONTHS_BALANCE"] - df[c]
        new["AMT_BALANCE-d-AMT_CREDIT_LIMIT_ACTUAL"] = df["AMT_BALANCE"] / df["AMT_CREDIT_LIMIT_ACTUAL"]
        new["AMT_BALANCE-d-AMT_DRAWINGS_CURRENT"] = df["AMT_BALANCE"] / df["AMT_DRAWINGS_CURRENT"]
        new["AMT_DRAWINGS_CURRENT-d-AMT_CREDIT_LIMIT_ACTUAL"] = df["AMT_DRAWINGS_CURRENT"] / df["AMT_CREDIT_LIMIT_ACTUAL"]
        new["AMT_TOTAL_RECEIVABLE-m-AMT_RECEIVABLE_PRINCIPAL"] = df["AMT_TOTAL_RECEIVABLE"] - df["AMT_RECEIVABLE_PRINCIPAL"]
        new["AMT_RECEIVABLE_PRINCIPAL-d-AMT_TOTAL_RECEIVABLE"] = df["AMT_RECEIVABLE_PRINCIPAL"] / df["AMT_TOTAL_RECEIVABLE"]
        dd = df["SK_DPD"] - df["SK_DPD_DEF"]
        new["SK_DPD-m-SK_DPD_DEF"] = dd
        for t in [0, 5, 10, 15, 20, 25]:
            new[f"SK_DPD-m-SK_DPD_DEF_over{t}"] = (dd > t) * 1
        # keep his column order: the ratio block comes before the month block
        order = ([k for k in new if "-d-app_" in k] + [k for k in new if k.startswith("MONTHS_BALANCE-m-")]
                 + [k for k in new if "-d-app_" not in k and not k.startswith("MONTHS_BALANCE-m-")])
        add_cols(df, {k: new[k] for k in order})
        del new, dd; gc.collect()

        df = df.sort_values(["SK_ID_PREV", "MONTHS_BALANCE"], kind="mergesort").reset_index(drop=True)
        df, round1 = add_group_diff(df, "SK_ID_PREV", CC_DIFF_COLS)        # change vs. last month
        df = downcast(df)
        gc.collect()
        df, _ = add_group_diff(df, "SK_ID_PREV", round1)                   # change of the change
        gc.collect()

        df = replace_inf(downcast(df))
        _report("credit_card_balance", df)
        save_table(df, "credit_card_balance")
        del df; gc.collect()


# =============================================================================
# 5. bureau
# =============================================================================
BUREAU_DIFF_COLS = [
    "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
    "AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_OVERDUE", "DAYS_CREDIT_UPDATE", "AMT_ANNUITY",
    "AMT_CREDIT_SUM-d-app_AMT_INCOME_TOTAL", "AMT_CREDIT_SUM-d-app_AMT_CREDIT",
    "AMT_CREDIT_SUM-d-app_AMT_ANNUITY", "AMT_CREDIT_SUM-d-app_AMT_GOODS_PRICE",
    "AMT_CREDIT_SUM_DEBT-d-app_AMT_INCOME_TOTAL", "AMT_CREDIT_SUM_DEBT-d-app_AMT_CREDIT",
    "AMT_CREDIT_SUM_DEBT-d-app_AMT_ANNUITY", "AMT_CREDIT_SUM_DEBT-d-app_AMT_GOODS_PRICE",
    "AMT_CREDIT_SUM_LIMIT-d-app_AMT_INCOME_TOTAL", "AMT_CREDIT_SUM_LIMIT-d-app_AMT_CREDIT",
    "AMT_CREDIT_SUM_LIMIT-d-app_AMT_ANNUITY", "AMT_CREDIT_SUM_LIMIT-d-app_AMT_GOODS_PRICE",
    "AMT_CREDIT_SUM_OVERDUE-d-app_AMT_INCOME_TOTAL", "AMT_CREDIT_SUM_OVERDUE-d-app_AMT_CREDIT",
    "AMT_CREDIT_SUM_OVERDUE-d-app_AMT_ANNUITY", "AMT_CREDIT_SUM_OVERDUE-d-app_AMT_GOODS_PRICE",
    "AMT_CREDIT_SUM-m-AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_DEBT-d-AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM-m-AMT_CREDIT_SUM_DEBT-d-AMT_CREDIT_SUM_LIMIT",
    "AMT_CREDIT_SUM_DEBT-d-AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_DEBT-p-AMT_CREDIT_SUM_LIMIT",
    "AMT_CREDIT_SUM-d-debt-p-AMT_CREDIT_SUM_DEBT-p-AMT_CREDIT_SUM_LIMIT",
]


def prep_bureau(overwrite=False):
    if not overwrite and table_exists("bureau"):
        print("bureau: already done, skipping")
        return
    with timer("bureau"):
        df = pd.merge(read_csv("bureau"), get_trte(), on="SK_ID_CURR", how="left")
        new = {}
        for c1 in ["AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_OVERDUE"]:
            for c2 in COL_APP_MONEY:
                new[f"{c1}-d-{c2}"] = df[c1] / df[c2]
        for c1 in ["DAYS_CREDIT", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT"]:
            for c2 in COL_APP_DAY:
                new[f"{c1}-m-{c2}"] = df[c1] - df[c2]
                new[f"{c1}-d-{c2}"] = df[c1] / df[c2]
        new["DAYS_CREDIT_ENDDATE-m-DAYS_CREDIT"] = df["DAYS_CREDIT_ENDDATE"] - df["DAYS_CREDIT"]
        new["DAYS_ENDDATE_FACT-m-DAYS_CREDIT"] = df["DAYS_ENDDATE_FACT"] - df["DAYS_CREDIT"]
        new["DAYS_ENDDATE_FACT-m-DAYS_CREDIT_ENDDATE"] = df["DAYS_ENDDATE_FACT"] - df["DAYS_CREDIT_ENDDATE"]
        new["DAYS_CREDIT_UPDATE-m-DAYS_CREDIT"] = df["DAYS_CREDIT_UPDATE"] - df["DAYS_CREDIT"]
        new["DAYS_CREDIT_UPDATE-m-DAYS_CREDIT_ENDDATE"] = df["DAYS_CREDIT_UPDATE"] - df["DAYS_CREDIT_ENDDATE"]
        new["DAYS_CREDIT_UPDATE-m-DAYS_ENDDATE_FACT"] = df["DAYS_CREDIT_UPDATE"] - df["DAYS_ENDDATE_FACT"]
        s, debt, lim = df["AMT_CREDIT_SUM"], df["AMT_CREDIT_SUM_DEBT"], df["AMT_CREDIT_SUM_LIMIT"]
        new["AMT_CREDIT_SUM-m-AMT_CREDIT_SUM_DEBT"] = s - debt
        new["AMT_CREDIT_SUM_DEBT-d-AMT_CREDIT_SUM"] = debt / s
        new["AMT_CREDIT_SUM-m-AMT_CREDIT_SUM_DEBT-d-AMT_CREDIT_SUM_LIMIT"] = (s - debt) / lim
        new["AMT_CREDIT_SUM_DEBT-d-AMT_CREDIT_SUM_LIMIT"] = debt / lim
        new["AMT_CREDIT_SUM_DEBT-p-AMT_CREDIT_SUM_LIMIT"] = debt + lim
        new["AMT_CREDIT_SUM-d-debt-p-AMT_CREDIT_SUM_DEBT-p-AMT_CREDIT_SUM_LIMIT"] = s / (debt + lim)
        add_cols(df, new)
        del new; gc.collect()

        df = df.sort_values(["SK_ID_CURR", "DAYS_CREDIT"], kind="mergesort").reset_index(drop=True)
        df, _ = add_group_diff(df, "SK_ID_CURR", BUREAU_DIFF_COLS)

        df = replace_inf(downcast(df))
        _report("bureau", df)
        save_table(df, "bureau")
        del df; gc.collect()


# =============================================================================
# 6. bureau_balance
# =============================================================================
def prep_bureau_balance(overwrite=False):
    if not overwrite and table_exists("bureau_balance"):
        print("bureau_balance: already done, skipping")
        return
    with timer("bureau_balance"):
        df = read_csv("bureau_balance")
        df = df.sort_values(["SK_ID_BUREAU", "MONTHS_BALANCE"], kind="mergesort")
        df = pd.get_dummies(df, columns=["STATUS"], dtype=np.uint8)
        df = df.reset_index(drop=True)
        _report("bureau_balance", df)
        save_table(df, "bureau_balance")
        del df; gc.collect()


# =============================================================================
# Run everything
# =============================================================================
STEPS = {
    "application": prep_application,
    "previous_application": prep_previous_application,
    "POS_CASH_balance": prep_pos,
    "installments_payments": prep_installments,
    "credit_card_balance": prep_credit_card,
    "bureau": prep_bureau,
    "bureau_balance": prep_bureau_balance,
}


def _run_in_subprocess(name, overwrite):
    """
    Run one table in a fresh Python process. When that process ends, Windows gets
    ALL its memory back, so the next table starts with a clean slate.
    Output is streamed live into the notebook.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = (f"import warnings; warnings.filterwarnings('ignore'); import stage_a; "
            f"stage_a.STEPS[{name!r}](overwrite={overwrite})")
    proc = subprocess.Popen([sys.executable, "-u", "-c", code], cwd=str(Path(__file__).parent),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Stage A failed on '{name}' (exit code {proc.returncode}). "
                           "If the message above mentions memory, close other programs and re-run this cell: "
                           "finished tables are skipped.")


def run_stage_a(tables=None, overwrite=False):
    """Run Stage A for all tables (or a list of table names). Finished tables are skipped.
    Each table runs in its own process to keep memory low."""
    for name in (tables or STEPS):
        _run_in_subprocess(name, overwrite)
    print("Stage A finished.")


def summarize_stage_a():
    """One line per saved table: rows, columns, size on disk. Reads only file metadata."""
    import pyarrow.parquet as pq
    from common import table_path
    names = ["train", "test", "label", "sub", "previous_application", "POS_CASH_balance",
             "installments_payments", "installments_payments_delay", "installments_payments_notdelay",
             "credit_card_balance", "bureau", "bureau_balance"]
    rows = []
    for n in names:
        p = table_path(n)
        if p.exists():
            meta = pq.ParquetFile(p).metadata
            rows.append((n, meta.num_rows, meta.num_columns, p.stat().st_size / 1024 ** 2))
        else:
            rows.append((n, None, None, None))
    out = pd.DataFrame(rows, columns=["table", "rows", "columns", "size_MB"])
    out["size_MB"] = out["size_MB"].round(0)
    return out
