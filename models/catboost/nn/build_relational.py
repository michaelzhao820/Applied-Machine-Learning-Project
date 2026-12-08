"""Raw relational records -> padded per-applicant tensors for the HRSN model (no TARGET used).

For every applicant (train rows first, in load_data order, then test rows) we keep the most recent
records of each child table, *without aggregating them*:

    bureau             <= CAP['bur'] loans        (most recent DAYS_CREDIT first)
      bureau_balance   <= CAP['bb']  monthly rows (most recent first), each linked to its bureau slot
    previous_app       <= CAP['prev'] applications (most recent DAYS_DECISION first)
      installments     <= CAP['ins'] payment rows, linked to their previous-application slot
      POS_CASH         <= CAP['pos'] monthly rows, linked to prev slot
      credit_card      <= CAP['cc']  monthly rows, linked to prev slot

Events whose parent loan was truncated (or does not exist) are linked to an extra "orphan" slot
(index = CAP of the parent table).  Numerics: amounts -> sign*log1p(|x|), days -> years, then
standardised and clipped to [-5, 5]; NaN -> 0 plus a missing-indicator column for columns with
>1% missing.  Categoricals: 0 = padding, 1 = missing / rare (<30 rows), 2.. = categories.

    python nn/build_relational.py      # -> work/nn/rel.npz + work/nn/rel_meta.json   (~6 min)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import RAW_DIR, WORK_DIR, TRAIN_FEAT, TEST_FEAT, ID_COL  # noqa: E402

OUT = WORK_DIR / "nn"
OUT.mkdir(exist_ok=True)
CAP = dict(bur=24, bb=96, prev=24, ins=128, pos=64, cc=48)
DAYS_NA = 365243
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:6.0f}s] {m}", flush=True)


def ids_order():
    tr = pd.read_parquet(TRAIN_FEAT, columns=[ID_COL])[ID_COL].values
    te = pd.read_parquet(TEST_FEAT, columns=[ID_COL])[ID_COL].values
    return np.concatenate([tr, te]), len(tr)


def num_block(df, cols):
    """Transform + standardise numeric columns -> float32 matrix and list of output names."""
    outs, names = [], []
    for c in cols:
        x = df[c].astype("float64").replace([np.inf, -np.inf], np.nan)
        if c.startswith("DAYS"):
            x = x.where(x != DAYS_NA) / 365.25
        if c.startswith(("AMT", "CNT", "SK_DPD", "CREDIT_DAY", "DIFF")):
            x = np.sign(x) * np.log1p(np.abs(x))
        mu, sd = np.nanmean(x), np.nanstd(x) + 1e-6
        z = ((x - mu) / sd).clip(-5, 5)
        miss = z.isna()
        outs.append(z.fillna(0).values.astype("float32"))
        names.append(c)
        if miss.mean() > 0.01:
            outs.append(miss.values.astype("float32"))
            names.append(c + "_isna")
    return np.stack(outs, 1), names


def cat_block(df, cols):
    outs, vocab = [], {}
    for c in cols:
        s = df[c].astype(str).where(df[c].notna(), None)
        vc = s.value_counts()
        keep = vc[vc >= 30].index
        mp = {v: i + 2 for i, v in enumerate(keep)}
        outs.append(s.map(mp).fillna(1).values.astype("int16"))
        vocab[c] = len(mp) + 2
    return np.stack(outs, 1), vocab


def scatter(df, key_rank, cap, idx_app, n_app, arr):
    """arr rows (one per record) -> padded [n_app, cap, F] (records with rank >= cap are dropped)."""
    keep = (key_rank < cap) & (idx_app >= 0)
    out = np.zeros((n_app, cap, arr.shape[1]), dtype=arr.dtype)
    out[idx_app[keep], key_rank[keep]] = arr[keep]
    return out


def main():
    ids, n_train = ids_order()
    n_app = len(ids)
    pos_of = pd.Series(np.arange(n_app), index=ids)
    meta = dict(cap=CAP, n_train=int(n_train), n_app=int(n_app), tables={})
    save = {}

    # ------------------------------------------------------------------ bureau + bureau_balance
    b = pd.read_csv(RAW_DIR / "bureau.csv")
    b["DEBT_RATIO"] = b["AMT_CREDIT_SUM_DEBT"] / b["AMT_CREDIT_SUM"].replace(0, np.nan)
    b["OVERDUE_RATIO"] = b["AMT_CREDIT_SUM_OVERDUE"] / b["AMT_CREDIT_SUM"].replace(0, np.nan)
    b["ANN_RATIO"] = b["AMT_ANNUITY"] / b["AMT_CREDIT_SUM"].replace(0, np.nan)
    b = b.sort_values([ID_COL, "DAYS_CREDIT"], ascending=[True, False]).reset_index(drop=True)
    b["rk"] = b.groupby(ID_COL).cumcount().values
    b_app = pos_of.reindex(b[ID_COL]).fillna(-1).astype(int).values
    bnum, bnum_names = num_block(b, ["DAYS_CREDIT", "CREDIT_DAY_OVERDUE", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT",
                                     "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
                                     "AMT_CREDIT_SUM_LIMIT", "AMT_CREDIT_SUM_OVERDUE", "DAYS_CREDIT_UPDATE", "AMT_ANNUITY",
                                     "DEBT_RATIO", "OVERDUE_RATIO", "ANN_RATIO"])
    bcat, bvoc = cat_block(b, ["CREDIT_ACTIVE", "CREDIT_CURRENCY", "CREDIT_TYPE"])
    save["bur_num"] = scatter(b, b["rk"].values, CAP["bur"], b_app, n_app, bnum.astype("float16"))
    save["bur_cat"] = scatter(b, b["rk"].values, CAP["bur"], b_app, n_app, bcat)
    save["bur_len"] = np.minimum(np.bincount(b_app[b_app >= 0], minlength=n_app), CAP["bur"]).astype("int16")
    meta["tables"]["bur"] = dict(num=bnum_names, cat=bvoc, n_records=len(b),
                                 truncated_frac=float((b["rk"] >= CAP["bur"]).mean()))
    log(f"bureau {len(b):,} rows, truncated {(b['rk'] >= CAP['bur']).mean():.3%}")
    slot = pd.Series(np.where(b["rk"].values < CAP["bur"], b["rk"].values, CAP["bur"]), index=b["SK_ID_BUREAU"].values)
    app_of_bureau = pd.Series(b_app, index=b["SK_ID_BUREAU"].values)
    del bnum, bcat

    bb = pd.read_csv(RAW_DIR / "bureau_balance.csv")
    bb = bb[bb["SK_ID_BUREAU"].isin(app_of_bureau.index)]
    bb[ID_COL + "_pos"] = app_of_bureau.reindex(bb["SK_ID_BUREAU"]).values
    bb = bb.sort_values([ID_COL + "_pos", "MONTHS_BALANCE"], ascending=[True, False]).reset_index(drop=True)
    bb_rank = bb.groupby(ID_COL + "_pos").cumcount().values
    bb_app = bb[ID_COL + "_pos"].values.astype(int)
    bb["MONTHS"] = bb["MONTHS_BALANCE"] / 12.0
    bbnum = ((bb[["MONTHS"]].values - bb["MONTHS"].mean()) / bb["MONTHS"].std()).astype("float16")
    st = bb["STATUS"].map({"C": 2, "X": 3, "0": 4, "1": 5, "2": 6, "3": 7, "4": 8, "5": 9}).fillna(1).values.astype("int16")[:, None]
    par = slot.reindex(bb["SK_ID_BUREAU"]).values.astype("int16")[:, None]
    save["bb_num"] = scatter(bb, bb_rank, CAP["bb"], bb_app, n_app, bbnum)
    save["bb_cat"] = scatter(bb, bb_rank, CAP["bb"], bb_app, n_app, st)
    save["bb_par"] = scatter(bb, bb_rank, CAP["bb"], bb_app, n_app, par)[..., 0]
    save["bb_len"] = np.minimum(np.bincount(bb_app, minlength=n_app), CAP["bb"]).astype("int16")
    meta["tables"]["bb"] = dict(num=["MONTHS"], cat={"STATUS": 10}, n_records=len(bb), parent="bur",
                                truncated_frac=float((bb_rank >= CAP["bb"]).mean()))
    log(f"bureau_balance {len(bb):,} rows, truncated {(bb_rank >= CAP['bb']).mean():.3%}")
    del bb, b

    # ------------------------------------------------------------------ previous_application
    p = pd.read_csv(RAW_DIR / "previous_application.csv")
    for c in ["DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
        p[c] = p[c].where(p[c] != DAYS_NA)
    p["APP_CREDIT_RATIO"] = p["AMT_APPLICATION"] / p["AMT_CREDIT"].replace(0, np.nan)
    p["TOTAL_INTEREST"] = p["AMT_ANNUITY"] * p["CNT_PAYMENT"] / p["AMT_CREDIT"].replace(0, np.nan) - 1
    p["ANN_CREDIT"] = p["AMT_ANNUITY"] / p["AMT_CREDIT"].replace(0, np.nan)
    p = p.sort_values([ID_COL, "DAYS_DECISION"], ascending=[True, False]).reset_index(drop=True)
    p["rk"] = p.groupby(ID_COL).cumcount().values
    p_app = pos_of.reindex(p[ID_COL]).fillna(-1).astype(int).values
    pnum, pnum_names = num_block(p, ["AMT_ANNUITY", "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT", "AMT_GOODS_PRICE",
                                     "HOUR_APPR_PROCESS_START", "NFLAG_LAST_APPL_IN_DAY", "RATE_DOWN_PAYMENT", "DAYS_DECISION",
                                     "CNT_PAYMENT", "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION",
                                     "DAYS_LAST_DUE", "DAYS_TERMINATION", "NFLAG_INSURED_ON_APPROVAL", "APP_CREDIT_RATIO",
                                     "TOTAL_INTEREST", "ANN_CREDIT"])
    pcat, pvoc = cat_block(p, ["NAME_CONTRACT_TYPE", "WEEKDAY_APPR_PROCESS_START", "FLAG_LAST_APPL_PER_CONTRACT",
                               "NAME_CASH_LOAN_PURPOSE", "NAME_CONTRACT_STATUS", "NAME_PAYMENT_TYPE", "CODE_REJECT_REASON",
                               "NAME_TYPE_SUITE", "NAME_CLIENT_TYPE", "NAME_GOODS_CATEGORY", "NAME_PORTFOLIO",
                               "NAME_PRODUCT_TYPE", "CHANNEL_TYPE", "SELLERPLACE_AREA", "NAME_SELLER_INDUSTRY",
                               "NAME_YIELD_GROUP", "PRODUCT_COMBINATION"])
    save["prev_num"] = scatter(p, p["rk"].values, CAP["prev"], p_app, n_app, pnum.astype("float16"))
    save["prev_cat"] = scatter(p, p["rk"].values, CAP["prev"], p_app, n_app, pcat)
    save["prev_len"] = np.minimum(np.bincount(p_app[p_app >= 0], minlength=n_app), CAP["prev"]).astype("int16")
    meta["tables"]["prev"] = dict(num=pnum_names, cat=pvoc, n_records=len(p),
                                  truncated_frac=float((p["rk"] >= CAP["prev"]).mean()))
    log(f"previous_application {len(p):,} rows, truncated {(p['rk'] >= CAP['prev']).mean():.3%}")
    pslot = pd.Series(np.where(p["rk"].values < CAP["prev"], p["rk"].values, CAP["prev"]), index=p["SK_ID_PREV"].values)
    del pnum, pcat, p

    def child(name, fname, sort_col, num_cols, cat_cols, prep=None, usecols=None):
        d = pd.read_csv(RAW_DIR / fname, usecols=usecols)
        if prep:
            prep(d)
        d = d.sort_values([ID_COL, sort_col], ascending=[True, False]).reset_index(drop=True)
        rk = d.groupby(ID_COL).cumcount().values
        app = pos_of.reindex(d[ID_COL]).fillna(-1).astype(int).values
        num, names = num_block(d, num_cols)
        par = pslot.reindex(d["SK_ID_PREV"]).fillna(CAP["prev"]).values.astype("int16")[:, None]
        save[f"{name}_num"] = scatter(d, rk, CAP[name], app, n_app, num.astype("float16"))
        if cat_cols:
            cat, voc = cat_block(d, cat_cols)
            save[f"{name}_cat"] = scatter(d, rk, CAP[name], app, n_app, cat)
        else:
            voc = {}
        save[f"{name}_par"] = scatter(d, rk, CAP[name], app, n_app, par)[..., 0]
        save[f"{name}_len"] = np.minimum(np.bincount(app[app >= 0], minlength=n_app), CAP[name]).astype("int16")
        orphan = float((par[:, 0] == CAP["prev"]).mean())
        meta["tables"][name] = dict(num=names, cat=voc, n_records=len(d), parent="prev",
                                    truncated_frac=float((rk >= CAP[name]).mean()), orphan_frac=orphan)
        log(f"{fname} {len(d):,} rows, truncated {(rk >= CAP[name]).mean():.3%}, orphan-parent {orphan:.3%}")

    def prep_ins(d):
        d["DPD"] = (d["DAYS_ENTRY_PAYMENT"] - d["DAYS_INSTALMENT"])
        d["PAY_RATIO"] = d["AMT_PAYMENT"] / d["AMT_INSTALMENT"].replace(0, np.nan)
        d["DIFF"] = d["AMT_INSTALMENT"] - d["AMT_PAYMENT"]
        d["DPD_POS"] = d["DPD"].clip(lower=0)
        d["DPD"] = np.sign(d["DPD"]) * np.log1p(np.abs(d["DPD"]))
        d["DPD_POS"] = np.log1p(d["DPD_POS"])

    child("ins", "installments_payments.csv", "DAYS_INSTALMENT",
          ["NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT",
           "AMT_PAYMENT", "DPD", "DPD_POS", "PAY_RATIO", "DIFF"], [], prep_ins)

    def prep_mb(d):
        d["MONTHS"] = d["MONTHS_BALANCE"] / 12.0

    child("pos", "POS_CASH_balance.csv", "MONTHS_BALANCE",
          ["MONTHS", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE", "SK_DPD", "SK_DPD_DEF"], ["NAME_CONTRACT_STATUS"], prep_mb)

    def prep_cc(d):
        prep_mb(d)
        d["BAL_LIMIT"] = d["AMT_BALANCE"] / d["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
        d["PAY_MIN"] = d["AMT_PAYMENT_TOTAL_CURRENT"] / d["AMT_INST_MIN_REGULARITY"].replace(0, np.nan)

    child("cc", "credit_card_balance.csv", "MONTHS_BALANCE",
          ["MONTHS", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_CURRENT", "AMT_DRAWINGS_ATM_CURRENT",
           "AMT_PAYMENT_TOTAL_CURRENT", "AMT_INST_MIN_REGULARITY", "AMT_TOTAL_RECEIVABLE", "CNT_DRAWINGS_CURRENT",
           "CNT_INSTALMENT_MATURE_CUM", "SK_DPD", "SK_DPD_DEF", "BAL_LIMIT", "PAY_MIN"], ["NAME_CONTRACT_STATUS"], prep_cc)

    for k, v in save.items():
        if v.dtype == np.float16:
            assert np.isfinite(v).all(), k
    np.savez(OUT / "rel.npz", ids=ids, **save)
    for t in ("bur", "bb", "prev", "ins", "pos", "cc"):
        ln = save[f"{t}_len"]
        meta["tables"][t]["coverage_train"] = float((ln[:n_train] > 0).mean())
        meta["tables"][t]["coverage_test"] = float((ln[n_train:] > 0).mean())
        meta["tables"][t]["mean_len_train"] = float(ln[:n_train].mean())
    json.dump(meta, open(OUT / "rel_meta.json", "w"), indent=1)
    log(f"saved {OUT / 'rel.npz'}: " + ", ".join(f"{k}{list(v.shape)}" for k, v in save.items()))
    for t, m in meta["tables"].items():
        log(f"  {t}: coverage train {m['coverage_train']:.1%} test {m['coverage_test']:.1%}, mean len {m['mean_len_train']:.1f}")


if __name__ == "__main__":
    main()
