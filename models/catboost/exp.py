"""Experiment runner for the optimisation study. Same fixed `fold` column as the original pipeline.

    python opt/exp.py NAME [NAME ...]      # run registered experiments (skips ones already done)
    python opt/exp.py --force NAME
    python opt/exp.py --list

Every experiment writes opt/results/NAME.json (+ NAME_oof.npy, NAME_test.npy if requested).
Besides the clean CV AUC, each run also records, on the validation folds:
  * AUC / mean prediction when EXT_SOURCE_1-3 are set to NaN for 100% and 50% of rows
    (the weakness found in REPORT.md §6.5)
  * per-fold PredictionValuesChange importance (for leakage-free per-fold feature selection)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CB_DIR, WORK_DIR, ID_COL, N_FOLDS, SEED  # noqa: E402
from cv import BASE_PARAMS, get_logger  # noqa: E402
from load_data import load_data  # noqa: E402

OPT = CB_DIR / "opt"
RES_DIR = OPT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
EXTRA = WORK_DIR / "features_v2_extra.parquet"
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
TUNED = json.load(open(CB_DIR / "best_params.json"))["params"]  # tuned params, lr 0.025
logger = get_logger("opt", "../opt/logs/exp.log")


# ----------------------------------------------------------------------------- data
_CACHE = {}


def get_data(featset):
    """featset: 'base' or 'v2[:GROUPS]' with GROUPS a '+'-joined subset of RATE, BEH, CAT (default all)."""
    if featset in _CACHE:
        return _CACHE[featset]
    if "base" not in _CACHE:
        _CACHE["base"] = load_data()
    d = _CACHE["base"]
    if featset == "base":
        return d
    groups = featset.split(":")[1].split("+") if ":" in featset else ["RATE", "BEH", "CAT"]
    ex = pd.read_parquet(EXTRA).set_index(ID_COL)
    ex = ex[[c for c in ex.columns if c.split("_")[0] in groups]]
    cat_new = [c for c in ex.columns if c.startswith("CAT_")]
    tr = ex.reindex(d["train_ids"]).reset_index(drop=True)
    te = ex.reindex(d["test_ids"]).reset_index(drop=True)
    for c in cat_new:
        tr[c], te[c] = tr[c].fillna("NA").astype(str).astype(object), te[c].fillna("NA").astype(str).astype(object)
    nd = dict(d)
    nd["X_train"] = pd.concat([d["X_train"], tr], axis=1)
    nd["X_test"] = pd.concat([d["X_test"], te], axis=1)
    nd["cat_features"] = d["cat_features"] + cat_new
    _CACHE[featset] = nd
    return nd


def recompute_ext(X):
    e = X[EXT]
    X["EXT_MEAN"], X["EXT_STD"], X["EXT_MIN"], X["EXT_MAX"] = e.mean(1), e.std(1), e.min(1), e.max(1)
    X["EXT_PROD"] = e.prod(1, min_count=3)
    X["EXT_NAN_CNT"] = e.isna().sum(1)
    X["EXT_WEIGHTED"] = e.iloc[:, 0].fillna(0) * 2 + e.iloc[:, 1].fillna(0) + e.iloc[:, 2].fillna(0) * 3
    X["EXT2_CREDIT"] = X["EXT_SOURCE_2"] * X["AMT_CREDIT"]
    for c in ["EXT_MEAN", "EXT_STD", "EXT_MIN", "EXT_MAX", "EXT_PROD", "EXT_NAN_CNT", "EXT_WEIGHTED", "EXT2_CREDIT"]:
        X[c] = X[c].astype("float32")
    return X


def mask_ext(X, frac, rng, mode="all"):
    """mode='all': blank all three EXT for a share of rows; 'each': blank each EXT independently."""
    X = X.copy()
    if mode == "all":
        m = rng.random(len(X)) < frac
        X.loc[m, EXT] = np.nan
    else:
        for c in EXT:
            X.loc[rng.random(len(X)) < frac, c] = np.nan
    return recompute_ext(X)


# ----------------------------------------------------------------------------- experiments
def E(featset="base", lr=0.05, params=None, seeds=(SEED,), es="val", augment=None, select=None,
      predict_test=False, note="", drop=None):
    return dict(featset=featset, lr=lr, params=params or {}, seeds=list(seeds), es=es, augment=augment,
                select=select, predict_test=predict_test, note=note, drop=drop)


EXPS = {
    # --- reference & noise floor (screening at lr 0.05)
    "ref": E(note="tuned params @lr0.05, base features (= REPORT ablation 'with cat_features')"),
    "ref_s1": E(seeds=(1,), note="seed noise"),
    "ref_s2": E(seeds=(2,), note="seed noise"),
    "ref_innerES": E(es="inner", note="early stopping on a 10% inner split of the training folds"),
    # --- features
    "v2": E("v2", note="base + RATE + BEH + CAT"),
    "v2_rate": E("v2:RATE"),
    "v2_beh": E("v2:BEH"),
    "v2_cat": E("v2:CAT"),
    "v2_rate_beh": E("v2:RATE+BEH"),
    # --- per-fold feature selection (importance from fold models of the source experiment)
    "sel_top300": E(select=("ref", 300)),
    "sel_top200": E(select=("ref", 200)),
    "sel_nonzero": E(select=("ref", "nonzero")),
    # --- CatBoost-specific knobs
    "ctr1": E(params=dict(max_ctr_complexity=1), note="no categorical combinations"),
    "ctr2": E(params=dict(max_ctr_complexity=2)),
    "ohe10": E(params=dict(one_hot_max_size=10)),
    "bfa": E(params=dict(boost_from_average=True)),
    "lei1": E(params=dict(leaf_estimation_iterations=1)),
    "nanmax": E(params=dict(nan_mode="Max"), note="missing -> 'larger than max' side"),
    # --- EXT-missing robustness fixes
    "aug_ext05": E(augment=("all", 0.05), note="blank all EXT for 5% of training rows"),
    "aug_ext10": E(augment=("all", 0.10)),
    "aug_ext_each10": E(augment=("each", 0.10), note="blank each EXT independently w.p. 0.10"),
}


def register_late():
    """Final configs, chosen from the screening results (see OPT_REPORT.md §3)."""
    fs, aug = "v2", ("each", 0.10)
    EXPS.update({
        "final_ref": E("base", lr=0.025, predict_test=True, note="= original final model, rerun"),
        "final_v2": E(fs, lr=0.025, predict_test=True),
        "final_v2_aug": E(fs, lr=0.025, augment=aug, predict_test=True),
        "final_v2_aug_3seed": E(fs, lr=0.025, augment=aug, seeds=(42, 1, 2), predict_test=True),
        "final_ref_innerES": E("base", lr=0.025, es="inner"),
        "final_v2_aug_innerES": E(fs, lr=0.025, augment=aug, es="inner"),
        # drift (adversarial validation): drop bureau_balance aggregates (30% coverage in train vs 87% in test)
        "v2_noBB": E(fs, drop=["_BB_"], note="drop bureau_balance aggregates"),
        "v2_noBB_noREQ": E(fs, drop=["_BB_", "AMT_REQ_CREDIT_BUREAU", "BUREAU_REQ_SUM"]),
        "final_v2_aug_noDrift": E(fs, lr=0.025, augment=aug, predict_test=True, drop=["_BB_", "AMT_REQ_CREDIT_BUREAU", "BUREAU_REQ_SUM"]),
    })


register_late()


# ----------------------------------------------------------------------------- runner
def fold_columns(cfg, data, k):
    cols = list(data["X_train"].columns)
    if cfg.get("drop"):  # drop columns containing any of the given substrings (drift experiments)
        cols = [c for c in cols if not any(t in c for t in cfg["drop"])]
    if not cfg["select"]:
        return cols
    src, how = cfg["select"]
    imp = pd.Series(json.load(open(RES_DIR / f"{src}.json"))["importance"][k])
    imp = imp.reindex(cols).fillna(0)
    keep = imp[imp > 0].index if how == "nonzero" else imp.sort_values(ascending=False).index[:how]
    return [c for c in cols if c in set(keep)]


def run(name, cfg):
    data = get_data(cfg["featset"])
    X, y, folds = data["X_train"], data["y_train"], data["folds"]
    p = {**BASE_PARAMS, **TUNED, "learning_rate": cfg["lr"], **cfg["params"]}
    rng = np.random.default_rng(SEED)
    oof = np.zeros(len(y))
    rob = {"ext_missing_1.0": np.zeros(len(y)), "ext_missing_0.5": np.zeros(len(y))}
    test = np.zeros(len(data["X_test"])) if cfg["predict_test"] else None
    aucs, iters, times, imps, nfeat = [], [], [], [], []
    logger.info(f"=== {name}: {cfg} | X={X.shape}")
    for k in range(N_FOLDS):
        t0 = time.time()
        cols = fold_columns(cfg, data, k)
        cat = [c for c in data["cat_features"] if c in cols]
        tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
        Xtr, ytr = X.iloc[tr][cols], y[tr]
        if cfg["augment"]:
            mode, frac = cfg["augment"]
            Xtr = mask_ext(Xtr, frac, rng, mode)
        if cfg["es"] == "inner":
            Xfit, Xes, yfit, yes = train_test_split(Xtr, ytr, test_size=0.1, stratify=ytr, random_state=SEED)
        else:
            Xfit, yfit, Xes, yes = Xtr, ytr, X.iloc[va][cols], y[va]
        Xva = X.iloc[va][cols]
        vpools = {"clean": Pool(Xva, cat_features=cat)}
        for lvl in (1.0, 0.5):
            vpools[f"ext_missing_{lvl}"] = Pool(mask_ext(Xva, lvl, np.random.default_rng(100 + k)), cat_features=cat)
        fit_pool, es_pool = Pool(Xfit, yfit, cat_features=cat), Pool(Xes, yes, cat_features=cat)
        it_k = []
        for s in cfg["seeds"]:
            m = CatBoostClassifier(**{**p, "random_seed": s}, verbose=0)
            m.fit(fit_pool, eval_set=es_pool)
            oof[va] += m.predict_proba(vpools["clean"])[:, 1] / len(cfg["seeds"])
            for key in rob:
                rob[key][va] += m.predict_proba(vpools[key])[:, 1] / len(cfg["seeds"])
            if test is not None:
                test += m.predict_proba(Pool(data["X_test"][cols], cat_features=cat))[:, 1] / (N_FOLDS * len(cfg["seeds"]))
            it_k.append(int(m.get_best_iteration()))
            if s == cfg["seeds"][0]:
                imps.append(dict(zip(cols, m.get_feature_importance(type="PredictionValuesChange").round(6).tolist())))
        aucs.append(roc_auc_score(y[va], oof[va]))
        iters.append(it_k)
        nfeat.append(len(cols))
        times.append(time.time() - t0)
        logger.info(f"  {name} fold {k}: AUC={aucs[-1]:.5f} it={it_k} nfeat={len(cols)} "
                    f"AUC(EXT all NaN)={roc_auc_score(y[va], rob['ext_missing_1.0'][va]):.5f} {times[-1]:.0f}s")
    res = dict(name=name, cfg=cfg, params={k: v for k, v in p.items()}, fold_auc=aucs,
               mean_auc=float(np.mean(aucs)), std_auc=float(np.std(aucs)), oof_auc=float(roc_auc_score(y, oof)),
               best_iteration=iters, n_features=nfeat, total_time_s=float(sum(times)),
               mean_pred=float(oof.mean()),
               robustness={key: dict(auc=float(roc_auc_score(y, v)), mean_pred=float(v.mean())) for key, v in rob.items()},
               importance=imps)
    logger.info(f"=== {name}: mean AUC={res['mean_auc']:.5f} ± {res['std_auc']:.5f} OOF={res['oof_auc']:.5f} | "
                f"EXT-all-NaN AUC={res['robustness']['ext_missing_1.0']['auc']:.5f} "
                f"meanpred={res['robustness']['ext_missing_1.0']['mean_pred']:.4f} | {res['total_time_s']/60:.1f} min")
    json.dump(res, open(RES_DIR / f"{name}.json", "w"), indent=1)
    np.save(RES_DIR / f"{name}_oof.npy", oof.astype("float32"))
    if test is not None:
        np.save(RES_DIR / f"{name}_test.npy", test)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for n, c in EXPS.items():
            print(f"{n:20s} {'done' if (RES_DIR / f'{n}.json').exists() else '    '}  {c}")
        return
    for n in a.names:
        if (RES_DIR / f"{n}.json").exists() and not a.force:
            logger.info(f"skip {n} (done)")
            continue
        run(n, EXPS[n])


if __name__ == "__main__":
    main()
