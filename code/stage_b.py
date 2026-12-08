"""
Stage B - one row per applicant for each history table.
Adapted from ONODERA's scripts 001-002 and 101-604 (2nd place, Home Credit Default Risk).

Each "script" below keeps his number (f101, f102, ...) and his feature names.
Every script writes one or more feature GROUPS (see features.py) and is skipped if already done.

Changes vs. his code:
  * row-by-row Python loops replaced by vectorised pandas/numpy (same numbers)
  * work is done in column chunks so it fits in laptop memory
  * features saved in groups (Parquet) instead of ~140,000 single files
"""
import gc

import numpy as np
import pandas as pd

import utils_agg
from stage_a import CC_DIFF_COLS
from common import load_table, table_columns, timer, add_group_diff, downcast
from features import (KEY, split_train_test, save_part, start_group, finish_group, group_done,
                      constant_columns, get_dummies, label_encode, text_columns, train_ids, test_ids)

NUM_CHUNK = 40          # source columns aggregated at a time (memory control)
VAR_SAMPLE = 19999      # his remove_feature(sample_size=19999)


# =============================================================================
# helpers
# =============================================================================
def _flat(df_agg, prefix):
    df_agg.columns = [f"{prefix}{a}_{b}" for a, b in df_agg.columns]
    return df_agg


def _add_ratio_cols(df_agg):
    """His std-d-mean and max-d-min columns."""
    new = {}
    for c in df_agg.columns:
        if c.endswith("_std"):
            m = c[:-4] + "_mean"
            if m in df_agg.columns:
                new[f"{c}-d-mean"] = df_agg[c] / df_agg[m]
    for c in df_agg.columns:
        if c.endswith("_max"):
            m = c[:-4] + "_min"
            if m in df_agg.columns:
                new[f"{c}-d-min"] = df_agg[c] / df_agg[m]
    if new:
        df_agg = pd.concat([df_agg, pd.DataFrame(new, index=df_agg.index)], axis=1)
    return df_agg


def _sample_index(index, n=VAR_SAMPLE, seed=71):
    """Rows his df_agg.sample(19999, random_state=71) would pick (index = sorted applicant ids)."""
    s = pd.Series(np.arange(len(index)), index=index)
    return s.sample(n, random_state=seed).index if len(index) > n else index


def _drop_constant(df_agg, sample_idx):
    const = constant_columns(df_agg.loc[sample_idx])
    return df_agg.drop(columns=const)


def _save(group, part, df_agg, pref):
    tr, te = split_train_test(df_agg)
    return save_part(group, part, tr.add_prefix(pref), te.add_prefix(pref))


# =============================================================================
# 001 / 002 - application table itself
# =============================================================================
APP_CATS = ["NAME_CONTRACT_TYPE", "NAME_TYPE_SUITE", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE",
            "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "WEEKDAY_APPR_PROCESS_START",
            "ORGANIZATION_TYPE", "FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "WALLSMATERIAL_MODE"]


def f001():
    """All numeric application columns (after Stage A)."""
    start_group("f001")
    tr = load_table("train").drop(columns=[KEY, "TARGET"] + APP_CATS)
    te = load_table("test").drop(columns=[KEY] + APP_CATS)
    n = save_part("f001", "all", tr.add_prefix("f001_"), te[tr.columns].add_prefix("f001_"))
    finish_group("f001")
    print(f"    f001: {n} features")


def f002():
    """Label-encoded application categories (fitted on train + test)."""
    start_group("f002")
    tr = load_table("train", columns=APP_CATS)
    te = load_table("test", columns=APP_CATS)
    for c in APP_CATS:
        tr[c], te[c] = label_encode([tr[c], te[c]])
    n = save_part("f002", "all", tr.add_prefix("f002_"), te.add_prefix("f002_"))
    finish_group("f002")
    print(f"    f002: {n} features")


# =============================================================================
# 101-104 - previous applications: subsets x time windows
# =============================================================================
PREV_CATS = ["NAME_CONTRACT_TYPE", "WEEKDAY_APPR_PROCESS_START", "NAME_CASH_LOAN_PURPOSE",
             "NAME_CONTRACT_STATUS", "NAME_PAYMENT_TYPE", "CODE_REJECT_REASON", "NAME_TYPE_SUITE",
             "NAME_CLIENT_TYPE", "NAME_GOODS_CATEGORY", "NAME_PORTFOLIO", "NAME_PRODUCT_TYPE",
             "CHANNEL_TYPE", "NAME_SELLER_INDUSTRY", "NAME_YIELD_GROUP", "PRODUCT_COMBINATION"]

PREV_SUBSETS = [("NAME_CONTRACT_STATUS", "Approved", "approved_"),
                ("NAME_CONTRACT_STATUS", "Refused", "refused_"),
                ("NAME_YIELD_GROUP", "high", "nyg-high_"),
                ("NAME_YIELD_GROUP", "middle", "nyg-middle_"),
                ("NAME_YIELD_GROUP", "low_normal", "nyg-low_normal_"),
                ("NAME_YIELD_GROUP", "low_action", "nyg-low_action_"),
                ("active", 1, "active_"),
                ("completed", 1, "completed_")]

PREV_WINDOWS = {"f101": None,                  # all history
                "f102": (-365 * 1, 0),         # last year
                "f103": (-365 * 2, -365 * 1),  # 1-2 years ago
                "f104": (-365 * 3, -365 * 2)}  # 2-3 years ago


def _subset_aggregate(table, pref, subsets, cats, num_aggs, row_filter=None, count_name="COUNT"):
    """
    The pattern behind his 101-104 / 201-205 / 301-304 / ...:
    for each subset of the table, aggregate per applicant
      - numeric columns with the given statistics (+ std/mean and max/min ratios)
      - one-hot categories with mean and sum
      - number of rows
    then drop columns that are constant in a 19,999-applicant sample, and save.
    `row_filter(df) -> bool mask` restricts rows (e.g. a time window).
    """
    groups = [f"{pref}{p.rstrip('_')}" for _, _, p in subsets]
    for g in groups:
        start_group(g)

    # rows, subset masks, categories
    filt_cols = sorted({k for k, _, _ in subsets} | ({"DAYS_DECISION"} if row_filter else set()))
    cols = list(dict.fromkeys([KEY] + filt_cols + cats))          # unique, order kept
    base = load_table(table, columns=cols)
    keep = row_filter(base) if row_filter is not None else np.ones(len(base), bool)
    base = base.loc[keep]
    masks, samples = {}, {}
    for (k, v, p), g in zip(subsets, groups):
        m = (base[k] == v).to_numpy()
        masks[g] = m
        sub = base.loc[m]
        ids = np.sort(sub[KEY].unique())
        samples[g] = _sample_index(pd.Index(ids, name=KEY))
        # categories (mean, sum) + row count
        d = get_dummies(sub[[KEY] + cats])
        dummy_cols = [c for c in d.columns if any(c.startswith(c2 + "_") for c2 in cats)]
        agg = d.groupby(KEY)[dummy_cols].agg(["mean", "sum"])
        agg = _flat(agg, p)
        agg[f"{p}{count_name}"] = sub.groupby(KEY).size()
        agg = _drop_constant(agg, samples[g])
        _save(g, "cat", agg, pref)
        del d, agg, sub
    gc.collect()
    keep_idx = np.flatnonzero(keep)
    del base
    gc.collect()

    # numeric columns, in chunks
    num_cols = list(num_aggs)
    n_feat = {g: 0 for g in groups}
    for i in range(0, len(num_cols), NUM_CHUNK):
        chunk = num_cols[i:i + NUM_CHUNK]
        df = load_table(table, columns=[KEY] + chunk).iloc[keep_idx]
        for (k, v, p), g in zip(subsets, groups):
            sub = df.loc[masks[g]]
            agg = sub.groupby(KEY).agg({c: num_aggs[c] for c in chunk})
            agg = _add_ratio_cols(_flat(agg, p))
            agg = _drop_constant(agg, samples[g])
            n_feat[g] += _save(g, f"num{i // NUM_CHUNK:02d}", agg, pref)
            del sub, agg
        del df
        gc.collect()

    for g in groups:
        finish_group(g)
    return groups


def _prev_window_script(name):
    win = PREV_WINDOWS[name]
    row_filter = None
    if win is not None:
        lo, hi = win
        row_filter = lambda d: d["DAYS_DECISION"].between(lo, hi).to_numpy()
    groups = _subset_aggregate("previous_application", f"{name}_", PREV_SUBSETS, PREV_CATS,
                               utils_agg.prev_num_aggregations, row_filter, count_name="PREV_COUNT")
    print(f"    {name}: {len(groups)} groups written")


def f101(): _prev_window_script("f101")
def f102(): _prev_window_script("f102")
def f103(): _prev_window_script("f103")
def f104(): _prev_window_script("f104")


# =============================================================================
# 105 - previous applications: counts, paid/unpaid amounts, future payment burden
# =============================================================================
def f105():
    start_group("f105")
    pcols = (["SK_ID_CURR", "NAME_CONTRACT_STATUS", "active", "completed", "total_debt", "amt_paid",
              "amt_unpaid", "cnt_paid", "cnt_unpaid", "AMT_ANNUITY", "DAYS_LAST_DUE_1ST_VERSION",
              "DAYS_DECISION"])
    allc = table_columns("previous_application")
    fut = [c for c in allc if c.startswith("future_payment_")]
    past = [c for c in allc if c.startswith("past_payment_")]
    prev = load_table("previous_application", columns=pcols + fut + past)

    # subsets, each with only the columns it needs (saves memory)
    base = pd.DataFrame(index=pd.Index(np.sort(prev[KEY].unique()), name=KEY))
    st = prev["NAME_CONTRACT_STATUS"]
    m_app, m_ref = (st == "Approved").to_numpy(), (st == "Refused").to_numpy()
    m_act, m_cmp = (prev["active"] == 1).to_numpy(), (prev["completed"] == 1).to_numpy()
    gr = prev[[KEY, "DAYS_DECISION"]].groupby(KEY)
    gr_app = prev.loc[m_app, [KEY, "total_debt", "amt_paid", "amt_unpaid", "cnt_paid", "cnt_unpaid",
                              "DAYS_DECISION"] + past].groupby(KEY)
    gr_ref = prev.loc[m_ref, [KEY, "DAYS_DECISION"]].groupby(KEY)
    gr_act = prev.loc[m_act, [KEY, "AMT_ANNUITY", "DAYS_LAST_DUE_1ST_VERSION"] + fut].groupby(KEY)
    gr_cmp = prev.loc[m_cmp, [KEY, "AMT_ANNUITY"]].groupby(KEY)
    del prev
    gc.collect()

    new = {}
    new["approved_cnt"] = gr_app.size()
    new["resfused_cnt"] = gr_ref.size()          # (his spelling)
    new["active_cnt"] = gr_act.size()
    new["completed_cnt"] = gr_cmp.size()
    base = base.join(pd.DataFrame(new))
    base["app-p-ref_cnt"] = base["approved_cnt"] + base["resfused_cnt"]
    base["approved_ratio"] = base["approved_cnt"] / base["app-p-ref_cnt"]
    base["active_ratio"] = base["active_cnt"] / base["approved_cnt"]

    new = {}
    for c in ["total_debt", "amt_paid", "amt_unpaid", "cnt_paid", "cnt_unpaid"]:
        new[f"{c}_min"] = gr_app[c].min()
        new[f"{c}_mean"] = gr_app[c].mean()
        new[f"{c}_max"] = gr_app[c].max()
        new[f"{c}_sum"] = gr_app[c].sum()
    base = base.join(pd.DataFrame(new))
    for s in ["min", "mean", "max", "sum"]:
        base[f"amt_paid-d-unpaid_{s}"] = base[f"amt_paid_{s}"] / base[f"amt_unpaid_{s}"]
    for s in ["min", "mean", "max", "sum"]:
        base[f"cnt_paid-d-unpaid_{s}"] = base[f"cnt_paid_{s}"] / base[f"cnt_unpaid_{s}"]

    new = {}
    c = "AMT_ANNUITY"
    for tag, g in [("act", gr_act), ("cmp", gr_cmp)]:
        new[f"{c}_{tag}_min"] = g[c].min()
        new[f"{c}_{tag}_mean"] = g[c].mean()
        new[f"{c}_{tag}_max"] = g[c].max()
        new[f"{c}_{tag}_sum"] = g[c].sum()
    c = "DAYS_LAST_DUE_1ST_VERSION"
    new[f"{c}_act_min"] = gr_act[c].min()
    new[f"{c}_act_mean"] = gr_act[c].mean()
    new[f"{c}_act_max"] = gr_act[c].max()
    new[f"{c}_act_sum"] = gr_act[c].sum()
    new["DAYS_DECISION_min"] = gr["DAYS_DECISION"].min()
    new["DAYS_DECISION_max"] = gr["DAYS_DECISION"].max()
    base = base.join(pd.DataFrame(new))
    base["amt_paid_sum-d-total_debt_sum"] = base["amt_paid_sum"] / base["total_debt_sum"]
    base["amt_paid_sum-d-amt_unpaid_sum"] = base["amt_paid_sum"] / base["amt_unpaid_sum"]
    new = {"DAYS_DECISION_app_min": gr_app["DAYS_DECISION"].min(),
           "DAYS_DECISION_app_max": gr_app["DAYS_DECISION"].max(),
           "DAYS_DECISION_ref_min": gr_ref["DAYS_DECISION"].min(),
           "DAYS_DECISION_ref_max": gr_ref["DAYS_DECISION"].max()}
    base = base.join(pd.DataFrame(new))

    # future payments of active loans, past payments of approved loans (per month)
    parts = []
    for grp, cols in [(gr_act, fut), (gr_app, past)]:
        g = grp[cols]
        for stat in ["sum", "min", "max", "mean"]:
            r = getattr(g, stat)().astype(np.float32)
            r.columns = [f"{c}_{stat}" for c in r.columns]
            parts.append(r)
            del r
            gc.collect()
    col_future_sum = [f"{c}_sum" for c in fut]
    col_past_sum = [f"{c}_sum" for c in past]
    base = base.join(pd.concat(parts, axis=1))
    del parts
    new = None
    del new, gr, gr_app, gr_ref, gr_act, gr_cmp
    base = base.astype(np.float32)
    gc.collect()

    app_cols = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_CREDIT-d-AMT_ANNUITY", "DAYS_BIRTH"]
    outs = []
    for which, ids in [("test", test_ids()), ("train", train_ids())]:
        a = load_table(which, columns=[KEY] + app_cols).set_index(KEY)
        a["AMT_ANNUITY"] = a["AMT_ANNUITY"].fillna(0)
        a.columns = ["app_" + c for c in a.columns]
        df = a.join(base, how="left").reindex(ids)
        outs.append(_f105_features(df, col_future_sum, col_past_sum).drop(columns=list(a.columns)))
    n = save_part("f105", "all", outs[1].add_prefix("f105_"), outs[0].add_prefix("f105_"))
    finish_group("f105")
    print(f"    f105: {n} features")


def _f105_features(df, col_future_sum, col_past_sum):
    new = {}
    new["total_debt_sum-p-app"] = df["total_debt_sum"] + df["app_AMT_CREDIT"]
    new["total_debt_sum-p-app-d-income"] = new["total_debt_sum-p-app"] / df["app_AMT_INCOME_TOTAL"]
    new["amt_unpaid_sum-p-app"] = df["amt_unpaid_sum"] + df["app_AMT_CREDIT"]
    new["amt_unpaid_sum-p-app-d-income"] = new["amt_unpaid_sum-p-app"] / df["app_AMT_INCOME_TOTAL"]
    df = pd.concat([df, pd.DataFrame(new, index=df.index).astype(np.float32)], axis=1)
    df[col_future_sum + col_past_sum] = df[col_future_sum + col_past_sum].fillna(0)

    # next months' total payments = previous active loans + the current loan
    tmp = np.ceil(df["app_AMT_CREDIT-d-AMT_ANNUITY"].to_numpy(dtype=np.float64, na_value=np.nan))
    ann = df["app_AMT_ANNUITY"].to_numpy(dtype=np.float64, na_value=np.nan)
    new, col_1 = {}, []
    for i, c in enumerate(col_future_sum):
        c1 = f"prevapp_future_payment_{i + 1}m"
        new[c1] = df[c].to_numpy(dtype=np.float64, na_value=np.nan) + np.minimum(tmp, 1) * ann
        tmp = np.maximum(tmp - 1, 0)
        col_1.append(c1)
    new = pd.DataFrame(new, index=df.index)
    for k in range(2, 7):
        new[f"prevapp_future_payment_1vs{k}"] = new["prevapp_future_payment_1m"] / new[f"prevapp_future_payment_{k}m"]
    new["prevapp_future_payment_max"] = new[col_1].max(axis=1)
    new["prev_future_payment_max"] = new["prevapp_future_payment_max"] - df["app_AMT_ANNUITY"]
    new["future_payment_app_ratio"] = new["prevapp_future_payment_max"] / new["prev_future_payment_max"]
    for tag, ref in [("income", "app_AMT_INCOME_TOTAL"), ("credit", "app_AMT_CREDIT"), ("annuity", "app_AMT_ANNUITY")]:
        new[f"prevapp_future_payment_max-d-{tag}"] = new["prevapp_future_payment_max"] / df[ref]
    for tag, ref in [("income", "app_AMT_INCOME_TOTAL"), ("credit", "app_AMT_CREDIT"), ("annuity", "app_AMT_ANNUITY")]:
        new[f"prev_future_payment_max-d-{tag}"] = new["prev_future_payment_max"] / df[ref]
    new["past_payment_sum_max"] = df[col_past_sum].max(axis=1)
    for tag, ref in [("income", "app_AMT_INCOME_TOTAL"), ("credit", "app_AMT_CREDIT"), ("annuity", "app_AMT_ANNUITY")]:
        new[f"past_payment_sum_max-d-{tag}"] = new["past_payment_sum_max"] / df[ref]
    new["future_vs_past_max"] = new["prevapp_future_payment_max"] / new["past_payment_sum_max"]
    new["future_vs_past_max_withoutapp"] = new["prev_future_payment_max"] / new["past_payment_sum_max"]
    new["future_vs_past_max-vs-withoutapp"] = new["future_vs_past_max"] / new["future_vs_past_max_withoutapp"]
    new["future_vs_past_max-d-income"] = new["prevapp_future_payment_max-d-income"] / new["past_payment_sum_max-d-income"]
    new["DAYS_DECISION_min-m-DAYS_BIRTH"] = df["DAYS_DECISION_min"] - df["app_DAYS_BIRTH"]
    new["DAYS_DECISION_max-m-DAYS_BIRTH"] = df["DAYS_DECISION_max"] - df["app_DAYS_BIRTH"]
    return pd.concat([df, new.astype(np.float32)], axis=1)


# =============================================================================
# 106 - previous applications: history of each category as a "decimal" sequence
# =============================================================================
F106_COLS = ["NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS", "CODE_REJECT_REASON", "NAME_YIELD_GROUP",
             "NAME_GOODS_CATEGORY", "NAME_PORTFOLIO", "NAME_PRODUCT_TYPE", "NAME_SELLER_INDUSTRY",
             "CHANNEL_TYPE", "NAME_PAYMENT_TYPE"]


def f106():
    """
    For each applicant, the 0/1 sequence 'was application k of category v?' (oldest first) is
    written as a decimal number: [1,0,1] -> 1.01. Also for approved / refused / approved+refused only.
    No applications in that subset -> -1. (His per-applicant loop, vectorised.)
    """
    start_group("f106")
    prev = load_table("previous_application", columns=[KEY, "DAYS_DECISION"] + F106_COLS)
    prev = prev.sort_values([KEY, "DAYS_DECISION"], kind="mergesort").reset_index(drop=True)
    ids = pd.Index(prev[KEY].unique(), name=KEY)
    st = prev["NAME_CONTRACT_STATUS"]
    subsets = {"": np.ones(len(prev), bool),
               "_app": (st == "Approved").to_numpy(),
               "_ref": (st == "Refused").to_numpy(),
               "_appref": st.isin(["Approved", "Refused"]).to_numpy()}
    # position of each row inside its applicant's (sub)sequence -> weight 10^-position
    codes = np.searchsorted(ids.to_numpy(), prev[KEY].to_numpy())
    weights, has = {}, {}
    for tag, m in subsets.items():
        pos = prev.loc[m].groupby(KEY).cumcount().to_numpy()
        w = np.zeros(len(prev))
        w[m] = 10.0 ** (-pos.astype(np.float64))
        weights[tag] = w
        has[tag] = np.bincount(codes, weights=m.astype(float), minlength=len(ids)) > 0
    out = {}
    for c in F106_COLS:
        for v in list(prev[c].unique()):
            hit = (prev[c] == v).fillna(False).to_numpy(dtype=bool)
            for tag in subsets:
                val = np.bincount(codes, weights=hit * weights[tag], minlength=len(ids))
                out[f"{c}-{v}{tag}"] = np.where(has[tag], val, -1.0)
    base = pd.DataFrame(out, index=ids)
    base = base.drop(columns=constant_columns(base))
    tr, te = split_train_test(base)
    n = save_part("f106", "all", tr.add_prefix("f106_"), te.add_prefix("f106_"))
    finish_group("f106")
    print(f"    f106: {n} features")


# =============================================================================
# 108 / 109 - the latest / the first previous application, all its columns
# =============================================================================
def _prev_one_row(name, keep):
    start_group(name)
    pv = load_table("previous_application", columns=[KEY, "DAYS_DECISION"])
    order = pv.sort_values([KEY, "DAYS_DECISION"], ascending=[True, False], kind="mergesort")
    rows = order.drop_duplicates(KEY, keep=keep).index.to_numpy()
    ids = pv.loc[rows, KEY].to_numpy()
    del pv, order
    cols = [c for c in table_columns("previous_application") if c not in (KEY, "SK_ID_PREV")]
    n = 0
    for i in range(0, len(cols), 100):
        chunk = cols[i:i + 100]
        d = load_table("previous_application", columns=chunk).iloc[rows]
        d.index = pd.Index(ids, name=KEY)
        for c in text_columns(d):
            d[c] = label_encode([d[c]])[0].to_numpy()
        n += _save(name, f"p{i // 100:02d}", d, f"{name}_")
        del d
        gc.collect()
    finish_group(name)
    print(f"    {name}: {n} features")


def f108(): _prev_one_row("f108", "first")   # latest application
def f109(): _prev_one_row("f109", "last")    # first application


# =============================================================================
# Generic "aggregate per applicant" used by POS / installments / credit card / bureau
# =============================================================================
def _add_ratios(df_agg, ratios):
    """His extra columns: std/mean ('d-mean'), max/min ('d-min'), max-min ('m-min')."""
    new = {}
    cols = set(df_agg.columns)
    if "d-mean" in ratios:
        for c in df_agg.columns:
            if c.endswith("_std") and c[:-4] + "_mean" in cols:
                new[f"{c}-d-mean"] = df_agg[c] / df_agg[c[:-4] + "_mean"]
    for c in df_agg.columns:
        if c.endswith("_max") and c[:-4] + "_min" in cols:
            if "d-min" in ratios:
                new[f"{c}-d-min"] = df_agg[c] / df_agg[c[:-4] + "_min"]
            if "m-min" in ratios:
                new[f"{c}-m-min"] = df_agg[c] - df_agg[c[:-4] + "_min"]
    if new:
        df_agg = pd.concat([df_agg, pd.DataFrame(new, index=df_agg.index)], axis=1)
    return df_agg


def _aggregate(pref, specs, cats, num_aggs, ratios, count_name, var_filter,
               window=None, need_cols=(), loader=None, base_hook=None, columns_of=None):
    """
    specs: list of (group_suffix, name_prefix, table, mask_fn or None).
      - group_suffix '' -> group is e.g. 'f201'; 'delay' -> 'f301_delay'
      - name_prefix is put in front of every feature name (his `prefix` / `pref`)
      - mask_fn(base) -> bool array selects the rows of that subset
    window: (column, low, high) keeps rows with low <= column <= high.
    loader(table, columns) -> DataFrame (default: Stage A table on disk).
    base_hook(table, base) -> base, to add helper columns (e.g. contract type).
    For every subset: categories (one-hot mean & sum), row count, numeric stats (+ ratios),
    optional removal of columns constant in a 19,999-applicant sample; then saved.
    """
    loader = loader or (lambda t, c: load_table(t, columns=c))
    columns_of = columns_of or table_columns
    groups = [pref.rstrip("_") + (f"_{g}" if g else "") for g, _, _, _ in specs]
    for g in groups:
        start_group(g)
    tables = list(dict.fromkeys(t for _, _, t, _ in specs))
    for table in tables:
        my = [(g, sp) for g, sp in zip(groups, specs) if sp[2] == table]
        wcols = [window[0]] if window else []
        cols = list(dict.fromkeys([KEY] + wcols + list(need_cols) + cats))
        base = loader(table, cols)
        if base_hook is not None:
            base = base_hook(table, base)
        keep = base[window[0]].between(window[1], window[2]).to_numpy() if window else np.ones(len(base), bool)
        base = base.loc[keep]
        masks, samples = {}, {}
        for g, (_, p, _, mfn) in my:
            m = mfn(base) if mfn is not None else np.ones(len(base), bool)
            masks[g] = m
            sub = base.loc[m]
            ids = np.sort(sub[KEY].dropna().unique())
            samples[g] = _sample_index(pd.Index(ids, name=KEY)) if var_filter else None
            agg = pd.DataFrame(index=pd.Index(ids, name=KEY))
            if cats:
                d = get_dummies(sub[[KEY] + cats])
                dummy_cols = [c for c in d.columns if any(c.startswith(c2 + "_") for c2 in cats)]
                if dummy_cols:
                    agg = _flat(d.groupby(KEY)[dummy_cols].agg(["mean", "sum"]), p)
                del d
            agg[f"{p}{count_name}"] = sub.groupby(KEY).size()
            if var_filter:
                agg = _drop_constant(agg, samples[g])
            _save(g, "cat", agg, pref)
            del sub, agg
        keep_idx = np.flatnonzero(keep)
        del base
        gc.collect()

        avail = set(columns_of(table))
        num_cols = [c for c in num_aggs if c in avail]      # (his dictionaries list a few columns that some tables lack)
        for i in range(0, len(num_cols), NUM_CHUNK):
            chunk = num_cols[i:i + NUM_CHUNK]
            df = loader(table, [KEY] + chunk).iloc[keep_idx]
            for g, (_, p, _, _) in my:
                sub = df.loc[masks[g]]
                agg = sub.groupby(KEY).agg({c: num_aggs[c] for c in chunk})
                agg = _add_ratios(_flat(agg, p), ratios)
                if var_filter:
                    agg = _drop_constant(agg, samples[g])
                _save(g, f"num{i // NUM_CHUNK:02d}", agg, pref)
                del sub, agg
            del df
            gc.collect()
    for g in groups:
        finish_group(g)
    print(f"    {pref.rstrip('_')}: {len(groups)} group(s) written")
    return groups


# =============================================================================
# 201-205 - POS_CASH_balance (monthly status of POS / cash loans)
# =============================================================================
POS_WINDOWS = {"f201": (-12 * 10, 0), "f202": (-12 * 1, 0), "f203": (-12 * 2, -12 * 1),
               "f204": (-12 * 3, -12 * 2), "f205": (-12 * 0.5, 0)}


def _pos_script(name):
    lo, hi = POS_WINDOWS[name]
    _aggregate(f"{name}_", [("", "", "POS_CASH_balance", None)], ["NAME_CONTRACT_STATUS"],
               utils_agg.pos_num_aggregations, ("d-mean", "d-min"), "POS_COUNT", True,
               window=("MONTHS_BALANCE", lo, hi))


def f201(): _pos_script("f201")
def f202(): _pos_script("f202")
def f203(): _pos_script("f203")
def f204(): _pos_script("f204")
def f205(): _pos_script("f205")


# =============================================================================
# 301-305, 310, 330-332 - installments_payments
# =============================================================================
INS_TABLES = [("", "", "installments_payments"),
              ("delay", "delay_", "installments_payments_delay"),
              ("notdelay", "notdelay_", "installments_payments_notdelay")]
INS_WINDOWS = {"f301": (-365 * 10, 0), "f302": (-365 * 1, 0), "f303": (-365 * 2, -365 * 1),
               "f304": (-365 * 3, -365 * 2), "f310": (-365 * 0.5, 0)}


def _ins_window_script(name, window):
    specs = [(g, p, t, None) for g, p, t in INS_TABLES]
    _aggregate(f"{name}_", specs, [], utils_agg.ins_num_aggregations, ("d-mean", "d-min", "m-min"),
               "INS_COUNT", True, window=window)


def f301(): _ins_window_script("f301", ("DAYS_INSTALMENT",) + INS_WINDOWS["f301"])
def f302(): _ins_window_script("f302", ("DAYS_INSTALMENT",) + INS_WINDOWS["f302"])
def f303(): _ins_window_script("f303", ("DAYS_INSTALMENT",) + INS_WINDOWS["f303"])
def f304(): _ins_window_script("f304", ("DAYS_INSTALMENT",) + INS_WINDOWS["f304"])
def f310(): _ins_window_script("f310", ("DAYS_INSTALMENT",) + INS_WINDOWS["f310"])
def f330(): _ins_window_script("f330", ("NUM_INSTALMENT_NUMBER", 0, 6))   # first 6 instalments
def f331(): _ins_window_script("f331", ("NUM_INSTALMENT_NUMBER", 0, 3))   # first 3
def f332(): _ins_window_script("f332", ("NUM_INSTALMENT_NUMBER", 0, 1))   # first one


CONTRACT_TYPES = [("Consumer loans", "con_"), ("Cash loans", "cas_"), ("Revolving loans", "rev_"), ("NA", "nan_")]


def _prev_contract_type():
    p = load_table("previous_application", columns=["SK_ID_PREV", "NAME_CONTRACT_TYPE"])
    return p.drop_duplicates("SK_ID_PREV").set_index("SK_ID_PREV")["NAME_CONTRACT_TYPE"]


def _type_mask(t):
    if t == "NA":
        return lambda b: b["NAME_CONTRACT_TYPE"].isna().to_numpy()
    return lambda b: (b["NAME_CONTRACT_TYPE"] == t).fillna(False).to_numpy(dtype=bool)


def f305():
    """Installments split by the contract type of the loan (consumer / cash / revolving / unknown)."""
    ctype = _prev_contract_type()

    def hook(table, base):
        base["NAME_CONTRACT_TYPE"] = base["SK_ID_PREV"].map(ctype)
        return base
    specs = [(f"{p}{cp}".rstrip("_"), f"{p}{cp}", t, _type_mask(ct))
             for g, p, t in INS_TABLES for ct, cp in CONTRACT_TYPES]
    _aggregate("f305_", specs, [], utils_agg.ins_num_aggregations, ("d-mean", "d-min", "m-min"),
               "INS_COUNT", True, window=("DAYS_INSTALMENT", -365 * 10, 0),
               need_cols=["SK_ID_PREV"], base_hook=hook)


# his 306-308 use the FULL table for 'notdelay_' (a quirk we keep for faithfulness)
INS_TABLES_306 = [("", "installments_payments"), ("delay_", "installments_payments_delay"),
                  ("notdelay_", "installments_payments")]
CONTRACT_TYPES_306 = [("Consumer loans", "cons_"), ("Cash loans", "cas_"), ("Revolving loans", "rev_"), ("NA", "nan_")]


def _days_between_payments(name, by):
    """306: gaps between payment dates within each loan; 307: across all of an applicant's loans."""
    ctype = _prev_contract_type()
    groups = [f"{name}_{p}{cp}".rstrip("_") for p, _ in INS_TABLES_306 for _, cp in CONTRACT_TYPES_306]
    for g in groups:
        start_group(g)
    for p, table in INS_TABLES_306:
        df = load_table(table, columns=[KEY, "SK_ID_PREV", "DAYS_ENTRY_PAYMENT"])
        df = df.drop_duplicates([by, "DAYS_ENTRY_PAYMENT"])
        df = df[df["DAYS_ENTRY_PAYMENT"].between(-365 * 10, 0)]
        df = df.sort_values([by, "DAYS_ENTRY_PAYMENT"], kind="mergesort")
        df["NAME_CONTRACT_TYPE"] = df["SK_ID_PREV"].map(ctype)
        for ct, cp in CONTRACT_TYPES_306:
            g = f"{name}_{p}{cp}".rstrip("_")
            d = df[_type_mask(ct)(df)].copy()
            d["DEP_diff"] = d.groupby(by)["DAYS_ENTRY_PAYMENT"].diff()
            feat = d.groupby(KEY).agg({"DEP_diff": ["min", "mean", "max", "var", "nunique"]})
            feat = _flat(feat, "")
            feat = _drop_constant(feat, _sample_index(feat.index))
            _save(g, "all", feat, f"{name}_{p}{cp}")
            del d, feat
        del df
        gc.collect()
    for g in groups:
        finish_group(g)
    print(f"    {name}: {len(groups)} groups written")


def f306(): _days_between_payments("f306", "SK_ID_PREV")
def f307(): _days_between_payments("f307", KEY)


F308_COLS = ["NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT", "AMT_INSTALMENT",
             "AMT_PAYMENT", "AMT_ANNUITY", "CNT_PAYMENT", "AMT_PAYMENT-d-app_AMT_INCOME_TOTAL",
             "AMT_PAYMENT-d-app_AMT_CREDIT", "AMT_PAYMENT-d-app_AMT_ANNUITY", "AMT_PAYMENT-d-app_AMT_GOODS_PRICE",
             "NUM_INSTALMENT_ratio", "AMT_PAYMENT-d-AMT_ANNUITY", "days_delayed_payment", "amt_ratio",
             "amt_delta", "days_weighted_delay", "DPD", "DBD", "days_weighted_delay_tsw3"]


def f308():
    """Change from one payment to the next (within each loan), summarised per applicant."""
    ctype = _prev_contract_type()
    groups = [f"f308_{p}{cp}".rstrip("_") for p, _ in INS_TABLES_306 for _, cp in CONTRACT_TYPES_306]
    for g in groups:
        start_group(g)
    for p, table in INS_TABLES_306:
        base = load_table(table, columns=[KEY, "SK_ID_PREV", "DAYS_ENTRY_PAYMENT"])
        base["NAME_CONTRACT_TYPE"] = base["SK_ID_PREV"].map(ctype)
        for ct, cp in CONTRACT_TYPES_306:
            g = f"f308_{p}{cp}".rstrip("_")
            m = _type_mask(ct)(base)
            order = base.loc[m].sort_values(["SK_ID_PREV", "DAYS_ENTRY_PAYMENT"], kind="mergesort").index
            for j in range(0, len(F308_COLS), 10):
                chunk = F308_COLS[j:j + 10]
                d = load_table(table, columns=chunk).loc[order]
                d.insert(0, "SK_ID_PREV", base.loc[order, "SK_ID_PREV"].to_numpy())
                d.insert(0, KEY, base.loc[order, KEY].to_numpy())
                d = d.reset_index(drop=True)
                d, newc = add_group_diff(d, "SK_ID_PREV", chunk, out_dtype=np.float64)
                d = d[[KEY] + newc]          # (inf values kept, as in his code)
                feat = d.groupby(KEY).agg({c: ["min", "mean", "max", "var"] for c in newc})
                feat = _flat(feat, "")
                feat = _drop_constant(feat, _sample_index(feat.index))
                _save(g, f"p{j // 10}", feat, f"f308_{p}{cp}")
                del d, feat
                gc.collect()
        del base
        gc.collect()
    for g in groups:
        finish_group(g)
    print(f"    f308: {len(groups)} groups written")


def f309():
    """Monthly payment totals per loan, summarised per applicant."""
    cols = ["AMT_PAYMENT", "AMT_PAYMENT-d-app_AMT_INCOME_TOTAL", "AMT_PAYMENT-d-app_AMT_CREDIT",
            "AMT_PAYMENT-d-app_AMT_ANNUITY", "AMT_PAYMENT-d-app_AMT_GOODS_PRICE"]
    groups = [f"f309_{g}".rstrip("_") for g, _, _ in INS_TABLES]
    for g in groups:
        start_group(g)
    for (g, p, table), grp in zip(INS_TABLES, groups):
        df = load_table(table, columns=[KEY, "SK_ID_PREV", "month"] + cols)
        df = df.groupby([KEY, "SK_ID_PREV", "month"])[cols].sum().reset_index()
        agg = _flat(df.groupby(KEY).agg({c: ["min", "mean", "max", "var"] for c in cols}), p)
        agg[f"{p}INS_COUNT"] = df.groupby(KEY).size()
        agg = _drop_constant(agg, _sample_index(agg.index))
        _save(grp, "all", agg, "f309_")
        del df, agg
        gc.collect()
    for g in groups:
        finish_group(g)
    print(f"    f309: {len(groups)} groups written")


# =============================================================================
# 311-314 - installments summed per month (311), and 1-3 month rolling sums (312-314)
# =============================================================================
def _app_money():
    cols = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
    a = pd.concat([load_table("train", columns=[KEY] + cols), load_table("test", columns=[KEY] + cols)])
    return a.rename(columns={c: f"app_{c}" for c in cols})


def _raw_prev_payment():
    p = read_csv_raw("previous_application", usecols=["SK_ID_PREV", "AMT_ANNUITY", "CNT_PAYMENT"])
    p["CNT_PAYMENT"] = p["CNT_PAYMENT"].replace(0, np.nan)
    return p


def read_csv_raw(name, **kw):
    from common import read_csv
    return read_csv(name, **kw)


def _attach_app_prev(df):
    """Add app_* money columns (by applicant) and the previous loan's AMT_ANNUITY / CNT_PAYMENT
    (by SK_ID_PREV) without copying the whole table (same result as his two left merges)."""
    app = _app_money().drop_duplicates(KEY).set_index(KEY)
    for c in app.columns:
        df[c] = df[KEY].map(app[c])
    prev = _raw_prev_payment().drop_duplicates("SK_ID_PREV").set_index("SK_ID_PREV")
    for c in ["AMT_ANNUITY", "CNT_PAYMENT"]:
        df[c] = df["SK_ID_PREV"].map(prev[c])
    return df


def _payment_ratios(df):
    new = {}
    for c in ["app_AMT_INCOME_TOTAL", "app_AMT_CREDIT", "app_AMT_ANNUITY", "app_AMT_GOODS_PRICE"]:
        new[f"AMT_PAYMENT-d-{c}"] = df["AMT_PAYMENT"] / df[c]
    new["AMT_PAYMENT-d-AMT_ANNUITY"] = df["AMT_PAYMENT"] / df["AMT_ANNUITY"]
    new["AMT_PAYMENT-m-AMT_ANNUITY"] = df["AMT_PAYMENT"] - df["AMT_ANNUITY"]
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def _inf_to_nan(df):
    """+/-inf -> NaN, column by column (no full copy)."""
    from common import replace_inf
    return replace_inf(df)


def f311():
    start_group("f311")
    df = read_csv_raw("installments_payments", usecols=["SK_ID_PREV", KEY, "DAYS_ENTRY_PAYMENT", "AMT_PAYMENT"])
    df["month"] = np.floor(df["DAYS_ENTRY_PAYMENT"] / 30)
    df = df.groupby([KEY, "SK_ID_PREV", "month"]).sum().reset_index().drop(columns="DAYS_ENTRY_PAYMENT")
    df = _attach_app_prev(df)
    df = downcast(_payment_ratios(df))
    df = df.sort_values(["SK_ID_PREV", "month"], kind="mergesort").reset_index(drop=True)
    base = ["AMT_PAYMENT", "AMT_PAYMENT-d-app_AMT_INCOME_TOTAL", "AMT_PAYMENT-d-app_AMT_CREDIT",
            "AMT_PAYMENT-d-app_AMT_ANNUITY", "AMT_PAYMENT-d-app_AMT_GOODS_PRICE",
            "AMT_PAYMENT-d-AMT_ANNUITY", "AMT_PAYMENT-m-AMT_ANNUITY"]
    df = df[[KEY, "SK_ID_PREV", "month"] + base]
    gc.collect()
    df, r1 = add_group_diff(df, "SK_ID_PREV", base)
    df, r2 = add_group_diff(df, "SK_ID_PREV", r1)
    df = _inf_to_nan(df[df["month"].between(-12 * 1, 0)].copy())    # (same result as his: inf->NaN, then window)
    cols = base + r1 + r2
    agg = _flat(df.groupby(KEY).agg({c: ["min", "mean", "max", "var"] for c in cols}), "")
    n = _save("f311", "all", agg, "f311_")
    finish_group("f311")
    print(f"    f311: {n} features")


def _ins_shift_script(name, shift):
    start_group(name)
    df = read_csv_raw("installments_payments", usecols=["SK_ID_PREV", KEY, "DAYS_ENTRY_PAYMENT", "DAYS_INSTALMENT",
                                                        "AMT_INSTALMENT", "AMT_PAYMENT"])
    df["days_delayed_payment"] = df["DAYS_ENTRY_PAYMENT"] - df["DAYS_INSTALMENT"]
    df["amt_ratio"] = df["AMT_PAYMENT"] / df["AMT_INSTALMENT"]
    df["amt_delta"] = df["AMT_INSTALMENT"] - df["AMT_PAYMENT"]
    df["days_weighted_delay"] = df["amt_ratio"] * df["days_delayed_payment"]
    df["month"] = np.floor(df["DAYS_ENTRY_PAYMENT"] / 30)
    df = df.groupby([KEY, "SK_ID_PREV", "month"]).sum().reset_index()
    df = df.drop(columns=["DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT"])
    df = df.sort_values(["SK_ID_PREV", "month"], kind="mergesort").reset_index(drop=True)
    # rolling sum over this month and the previous `shift` months of the same loan
    merged = df.copy()
    vals = list(df.columns[3:])
    for i in range(1, shift + 1):
        df_s = df.shift(i)
        df_s.loc[df_s["SK_ID_PREV"] != df["SK_ID_PREV"], df.columns] = 0
        for c in vals:
            merged[c] += df_s[c]
    del df
    gc.collect()
    df = _attach_app_prev(merged)
    del merged
    df = downcast(_payment_ratios(df))
    df = df.sort_values(["SK_ID_PREV", "month"], kind="mergesort").reset_index(drop=True)
    base = ["days_delayed_payment", "amt_ratio", "amt_delta", "days_weighted_delay", "AMT_PAYMENT",
            "AMT_PAYMENT-d-app_AMT_INCOME_TOTAL", "AMT_PAYMENT-d-app_AMT_CREDIT", "AMT_PAYMENT-d-app_AMT_ANNUITY",
            "AMT_PAYMENT-d-app_AMT_GOODS_PRICE", "AMT_PAYMENT-d-AMT_ANNUITY", "AMT_PAYMENT-m-AMT_ANNUITY"]
    df = df[[KEY, "SK_ID_PREV", "month"] + base]
    gc.collect()
    df, r1 = add_group_diff(df, "SK_ID_PREV", base)
    df = _inf_to_nan(df[df["month"].between(-12 * 1, 0)].copy())    # (same result as his: inf->NaN, then window)
    cols = base + r1
    agg = _flat(df.groupby(KEY).agg({c: ["min", "mean", "max", "var", "sum"] for c in cols}), "")
    n = _save(name, "all", agg, f"{name}_")
    finish_group(name)
    print(f"    {name}: {n} features")


def f312(): _ins_shift_script("f312", 1)
def f313(): _ins_shift_script("f313", 2)
def f314(): _ins_shift_script("f314", 3)


# =============================================================================
# 318-322 - grids: number of late payments per (payment size bin x days-late bin)
# =============================================================================
GRIDS = {  # name: (day window, money column, money bins, delay bins, late?)
    "f318": ((-365 * 1, 0), "AMT_PAYMENT", 10, 10, True),
    "f319": ((-365 * 2, -365 * 1), "AMT_PAYMENT", 10, 10, True),
    "f320": ((-365 * 1, 0), "AMT_PAYMENT-d-app_AMT_INCOME_TOTAL", 20, 20, True),
    "f321": ((-365 * 1, 0), "amt_ratio", 20, 20, True),
    "f322": ((-365 * 1, 0), "amt_ratio", 100, 20, False),
}


def _grid_script(name):
    (lo, hi), money, q_money, q_delay, late = GRIDS[name]
    start_group(name)
    df = read_csv_raw("installments_payments")
    df = df[df["DAYS_INSTALMENT"].between(lo, hi)]
    if money != "AMT_PAYMENT":
        df = df.merge(_app_money(), on=KEY, how="left")
        df["AMT_PAYMENT-d-app_AMT_INCOME_TOTAL"] = df["AMT_PAYMENT"] / df["app_AMT_INCOME_TOTAL"]
        df["amt_ratio"] = df["AMT_PAYMENT"] / df["AMT_INSTALMENT"]
    df["delay"] = df["DAYS_ENTRY_PAYMENT"] - df["DAYS_INSTALMENT"]
    df = df[df["delay"] > 0] if late else df[df["delay"] <= 0]
    df["delay"] = df["delay"].astype(int)
    dq = pd.qcut(df["delay"], q_delay, duplicates="drop")
    df["delay_qcut"] = dq.map(lambda x: f"{int(x.left)}=<{int(x.right)}", na_action="ignore").astype(object)
    pq_ = pd.qcut(df[money], q_money, duplicates="drop")
    if money == "AMT_PAYMENT":
        df["pay_qcut"] = pq_.map(lambda x: f"{int(x.left)}=<{int(x.right)}", na_action="ignore").astype(object)
    else:
        df["pay_qcut"] = pq_.map(lambda x: f"{x.left}=<{x.right}", na_action="ignore").astype(object)
    df["all1"] = 1
    feat = pd.pivot_table(df, index=KEY, columns=["pay_qcut", "delay_qcut"], values="all1", aggfunc="sum")
    feat.columns = [f"pay{a}_delay{b}" for a, b in feat.columns]
    n = _save(name, "all", feat, f"{name}_")
    finish_group(name)
    print(f"    {name}: {n} features")


def f318(): _grid_script("f318")
def f319(): _grid_script("f319")
def f320(): _grid_script("f320")
def f321(): _grid_script("f321")
def f322(): _grid_script("f322")


# =============================================================================
# 401-405 - credit_card_balance; 406-411 - with 1-3 month rolling sums
# =============================================================================
CRE_WINDOWS = {"f401": (-12 * 10, 0), "f402": (-12 * 1, 0), "f403": (-12 * 2, -12 * 1),
               "f404": (-12 * 3, -12 * 2), "f405": (-12 * 0.5, 0)}


def _cre_window_script(name):
    lo, hi = CRE_WINDOWS[name]
    _aggregate(f"{name}_", [("", "", "credit_card_balance", None)], ["NAME_CONTRACT_STATUS"],
               utils_agg.cre_num_aggregations, ("d-mean", "d-min", "m-min"), "CRE_COUNT", False,
               window=("MONTHS_BALANCE", lo, hi))


def f401(): _cre_window_script("f401")
def f402(): _cre_window_script("f402")
def f403(): _cre_window_script("f403")
def f404(): _cre_window_script("f404")
def f405(): _cre_window_script("f405")


def _cre_shift_table(shift, per_applicant):
    """His 406-411 preprocessing: raw card table -> rolling sum over `shift` previous months
    (per card, or per applicant with all cards added up) -> ratios -> change vs. last month (x2)."""
    df = read_csv_raw("credit_card_balance")
    if per_applicant:
        df = df.drop(columns=["SK_ID_PREV", "NAME_CONTRACT_STATUS"])        # text column dropped by his sum()
        df = df.groupby([KEY, "MONTHS_BALANCE"]).sum().reset_index()
        idc, first = KEY, 2
        df = df.sort_values([KEY, "MONTHS_BALANCE"], kind="mergesort").reset_index(drop=True)
    else:
        idc, first = "SK_ID_PREV", 3
        df = df.sort_values(["SK_ID_PREV", "MONTHS_BALANCE"], kind="mergesort").reset_index(drop=True)
    merged = df.copy()
    vals = list(df.columns[first:])
    for i in range(1, shift + 1):
        df_s = df.shift(i)
        other = df_s[idc] != df[idc]
        num = [c for c in df.columns if c != "NAME_CONTRACT_STATUS"]
        df_s.loc[other, num] = 0
        if "NAME_CONTRACT_STATUS" in df_s:
            df_s.loc[other, "NAME_CONTRACT_STATUS"] = "NA"
        for c in vals:
            merged[c] = merged[c] + df_s[c]       # text column: statuses are concatenated ('ActiveActive')
        del df_s
    del df
    gc.collect()
    trte = pd.concat([load_table(w, columns=[KEY, "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"])
                      for w in ["train", "test"]]).drop_duplicates(KEY).set_index(KEY)
    df = merged
    del merged
    for c in trte.columns:                      # = his left merge with the application columns
        df[f"app_{c}"] = df[KEY].map(trte[c])
    del trte
    new = {}
    for c in ["AMT_BALANCE", "AMT_DRAWINGS_CURRENT"]:
        for ref in ["app_AMT_INCOME_TOTAL", "app_AMT_CREDIT", "app_AMT_ANNUITY", "app_AMT_GOODS_PRICE"]:
            new[f"{c}-d-{ref}"] = df[c] / df[ref]
    new["AMT_BALANCE-d-AMT_CREDIT_LIMIT_ACTUAL"] = df["AMT_BALANCE"] / df["AMT_CREDIT_LIMIT_ACTUAL"]
    new["AMT_BALANCE-d-AMT_DRAWINGS_CURRENT"] = df["AMT_BALANCE"] / df["AMT_DRAWINGS_CURRENT"]
    new["AMT_DRAWINGS_CURRENT-d-AMT_CREDIT_LIMIT_ACTUAL"] = df["AMT_DRAWINGS_CURRENT"] / df["AMT_CREDIT_LIMIT_ACTUAL"]
    dd = df["SK_DPD"] - df["SK_DPD_DEF"]
    new["SK_DPD-m-SK_DPD_DEF"] = dd
    for t in [0, 5, 10, 15, 20, 25]:
        new[f"SK_DPD-m-SK_DPD_DEF_over{t}"] = (dd > t) * 1
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    del new
    df = df.sort_values([idc, "MONTHS_BALANCE"], kind="mergesort").reset_index(drop=True)
    df, r1 = add_group_diff(df, idc, CC_DIFF_COLS[:30])
    df = downcast(df)
    # only the last 12 months are aggregated later: keep those rows + the row just before them
    # (needed for the second-round change); results for the kept months are unchanged
    mb, k = df["MONTHS_BALANCE"].to_numpy(), df[idc].to_numpy()
    inwin = (mb >= -12) & (mb <= 0)
    before = np.zeros(len(df), bool)
    before[:-1] = inwin[1:] & (k[:-1] == k[1:])
    df = df.loc[inwin | before].reset_index(drop=True)
    gc.collect()
    df, r2 = add_group_diff(df, idc, r1)
    df = _inf_to_nan(df)
    gc.collect()
    return df


CRE_SHIFT = {"f406": (1, False), "f407": (2, False), "f408": (3, False),
             "f409": (1, True), "f410": (2, True), "f411": (3, True)}


def _cre_shift_script(name):
    shift, per_app = CRE_SHIFT[name]
    df = _cre_shift_table(shift, per_app)
    cats = [] if per_app else ["NAME_CONTRACT_STATUS"]
    _aggregate(f"{name}_", [("", "", "mem", None)], cats, utils_agg.cre_num_aggregations, (), "CRE_COUNT", False,
               window=("MONTHS_BALANCE", -12 * 1, 0),
               loader=lambda t, c: df[c], columns_of=lambda t: list(df.columns))


def f406(): _cre_shift_script("f406")
def f407(): _cre_shift_script("f407")
def f408(): _cre_shift_script("f408")
def f409(): _cre_shift_script("f409")
def f410(): _cre_shift_script("f410")
def f411(): _cre_shift_script("f411")


# =============================================================================
# 501-510 - bureau
# =============================================================================
BURE_CATS = ["CREDIT_ACTIVE", "CREDIT_CURRENCY", "CREDIT_TYPE"]
BURE_WINDOWS = {"f501": (-365 * 10, 0), "f502": (-365 * 1, 0), "f503": (-365 * 2, -365 * 1),
                "f504": (-365 * 3, -365 * 2), "f506": (-365 * 0.5, 0),
                "f505": (-365 * 10, 0), "f507": (-365 * 1, 0), "f508": (-365 * 2, -365 * 1)}
ACT_CLS = [("Active", "Active_", "bureau", lambda b: (b["CREDIT_ACTIVE"] == "Active").fillna(False).to_numpy(dtype=bool)),
           ("Closed", "Closed_", "bureau", lambda b: (b["CREDIT_ACTIVE"] == "Closed").fillna(False).to_numpy(dtype=bool))]


def _bure_script(name):
    lo, hi = BURE_WINDOWS[name]
    if name in ("f505", "f507", "f508"):      # active and closed loans separately
        _aggregate(f"{name}_", ACT_CLS, ["CREDIT_CURRENCY", "CREDIT_TYPE"], utils_agg.bure_num_aggregations,
                   ("d-mean", "d-min", "m-min"), "BURE_COUNT", False, window=("DAYS_CREDIT", lo, hi),
                   need_cols=["CREDIT_ACTIVE"])
    else:
        _aggregate(f"{name}_", [("", "", "bureau", None)], BURE_CATS, utils_agg.bure_num_aggregations,
                   ("d-mean", "d-min", "m-min"), "BURE_COUNT", False, window=("DAYS_CREDIT", lo, hi))


def f501(): _bure_script("f501")
def f502(): _bure_script("f502")
def f503(): _bure_script("f503")
def f504(): _bure_script("f504")
def f505(): _bure_script("f505")
def f506(): _bure_script("f506")
def f507(): _bure_script("f507")
def f508(): _bure_script("f508")


def _bure_one_row(name, keep):
    """509: the latest bureau loan, 510: the first one - all columns, text label-encoded."""
    start_group(name)
    b = load_table("bureau")
    b = b.sort_values([KEY, "DAYS_CREDIT"], ascending=[True, False], kind="mergesort")
    b = b.drop_duplicates(KEY, keep=keep).set_index(KEY)
    for c in text_columns(b):
        b[c] = label_encode([b[c]])[0].to_numpy()
    n = _save(name, "all", b, f"{name}_")
    finish_group(name)
    print(f"    {name}: {n} features")


def f509(): _bure_one_row("f509", "first")
def f510(): _bure_one_row("f510", "last")


# =============================================================================
# 601-604 - bureau_balance (monthly status of bureau loans), active / closed loans
# =============================================================================
BB_WINDOWS = {"f601": (-12 * 10, 0), "f602": (-12 * 1, 0), "f603": (-12 * 2, -12 * 1), "f604": (-12 * 3, -12 * 2)}


def _bb_script(name):
    lo, hi = BB_WINDOWS[name]
    groups = [f"{name}_Active", f"{name}_Closed"]
    for g in groups:
        start_group(g)
    bb = load_table("bureau_balance")
    bb = bb[bb["MONTHS_BALANCE"].between(lo, hi)]
    bure = load_table("bureau", columns=[KEY, "SK_ID_BUREAU", "CREDIT_ACTIVE"])
    bb = bb.merge(bure, on="SK_ID_BUREAU", how="left")
    del bure
    for v, g in zip(["Active", "Closed"], groups):
        df = bb[bb["CREDIT_ACTIVE"] == v]
        agg = df.groupby(KEY).agg(utils_agg.bb_num_aggregations)
        agg.columns = [f"{v}_{a}_{b}" for a, b in agg.columns]
        agg = _add_ratios(agg, ("d-mean", "d-min"))
        agg[f"{v}_BURE_COUNT"] = df.groupby(KEY).size()
        cnt = df.groupby([KEY, "SK_ID_BUREAU"]).size().rename("CURR-BUREAU_cnt")
        g1 = cnt.groupby(level=0).agg(["min", "max", "mean", "sum", "var", "size"])
        g1.columns = [f"{v}_CURR-BUREAU_cnt_{c}" for c in g1.columns]
        agg = pd.concat([agg, g1], axis=1)
        _save(g, "all", agg, f"{name}_")
        del df, agg
    for g in groups:
        finish_group(g)
    print(f"    {name}: 2 groups written")


def f601(): _bb_script("f601")
def f602(): _bb_script("f602")
def f603(): _bb_script("f603")
def f604(): _bb_script("f604")


# =============================================================================
# Registry + runner
# =============================================================================
def _groups(name):
    """Feature groups each script writes (used to skip finished scripts)."""
    ins3 = [name] + [f"{name}_delay", f"{name}_notdelay"]
    types305 = [f"f305_{p}{c}".rstrip("_") for p in ["", "delay_", "notdelay_"] for c in ["con_", "cas_", "rev_", "nan_"]]
    types306 = [f"{name}_{p}{c}".rstrip("_") for p in ["", "delay_", "notdelay_"] for c in ["cons_", "cas_", "rev_", "nan_"]]
    special = {
        "f101": None, "f102": None, "f103": None, "f104": None,
        "f305": types305, "f306": types306, "f307": types306, "f308": types306,
        "f309": [f"f309_{g}".rstrip("_") for g in ["", "delay", "notdelay"]],
        "f505": [f"{name}_Active", f"{name}_Closed"], "f507": [f"{name}_Active", f"{name}_Closed"],
        "f508": [f"{name}_Active", f"{name}_Closed"],
    }
    if name in ("f101", "f102", "f103", "f104"):
        return [f"{name}_{p.rstrip('_')}" for _, _, p in PREV_SUBSETS]
    if name in special:
        return special[name]
    if name in ("f301", "f302", "f303", "f304", "f310", "f330", "f331", "f332"):
        return ins3
    if name in BB_WINDOWS:
        return [f"{name}_Active", f"{name}_Closed"]
    return [name]


SCRIPT_ORDER = (["f001", "f002", "f101", "f102", "f103", "f104", "f105", "f106", "f108", "f109",
                 "f201", "f202", "f203", "f204", "f205",
                 "f301", "f302", "f303", "f304", "f305", "f306", "f307", "f308", "f309", "f310",
                 "f311", "f312", "f313", "f314", "f318", "f319", "f320", "f321", "f322", "f330", "f331", "f332",
                 "f401", "f402", "f403", "f404", "f405", "f406", "f407", "f408", "f409", "f410", "f411",
                 "f501", "f502", "f503", "f504", "f505", "f506", "f507", "f508", "f509", "f510",
                 "f601", "f602", "f603", "f604"])
SCRIPTS = {n: (globals()[n], _groups(n)) for n in SCRIPT_ORDER}


def script_done(name):
    return all(group_done(g) for g in SCRIPTS[name][1])


def _run_in_subprocess(name):
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = (f"import warnings; warnings.filterwarnings('ignore'); import stage_b; "
            f"from common import timer\nwith timer('{name}'): stage_b.SCRIPTS[{name!r}][0]()")
    proc = subprocess.Popen([sys.executable, "-u", "-c", code], cwd=str(Path(__file__).parent),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Stage B failed on '{name}' (exit code {proc.returncode}). "
                           "Re-run the cell to continue: finished scripts are skipped.")


def run_stage_b(scripts=None, overwrite=False):
    """Run the given Stage B scripts (default: all). Each runs in its own process; finished ones are skipped."""
    for name in (scripts or SCRIPTS):
        if script_done(name) and not overwrite:
            print(f"{name}: already done, skipping")
            continue
        _run_in_subprocess(name)
    print("Stage B (these scripts) finished.")
