"""
Stage D - feature selection + final LightGBM.
Adapted from ONODERA's 181-185/790 (screening), 801 (ranking), 804 (choosing N) and 934 (final model).

Round 1  Screening: each batch of feature groups is tested ALONGSIDE the 248 application features
         (LightGBM, first 160,000 applicants, 400 trees at learning rate 0.05 = his 2,000 trees at 0.01).
         A feature survives if the model used it at least once.
Round 2  Ranking: the survivors are ranked by importance (split count + gain, each scaled to max 1).
         They do not fit in laptop memory all at once, so they are ranked in batches of <= 2,000;
         the lower half of each batch is dropped and this repeats until <= 1,250 remain. Those are
         ranked together with the application features using 4-fold CV models (his 801).
Round 3  For N = 300, 600, 800, 1,000: 5-fold CV with his final settings (learning rate 0.01, ...).
         The best N (smallest if within 0.0005 AUC) is the final model; its test predictions are
         written as the Kaggle submission.

Every step saves its results in WORK_DIR/selection and is skipped when re-run.
"""
import gc
import json
import math

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import config
from common import load_table, timer
from features import feature_index, group_features, list_groups, load_matrix, test_ids, train_ids, KEY

ROWS_SCREEN = 160_000      # his HEAD = 160000
MAX_BATCH = 2_000          # features per screening/ranking batch (memory limit)
MAX_FINAL = 1_250          # candidates ranked together in the final ranking (+ 248 application features)
N_LIST = (300, 600, 800, 1000)
TIE = 0.0005               # AUC difference treated as a tie when choosing N

P_SCREEN = {"objective": "binary", "learning_rate": 0.05, "max_depth": 6, "num_leaves": 63,
            "min_child_weight": 10, "min_data_in_leaf": 150, "reg_lambda": 0.5, "reg_alpha": 0.5,
            "colsample_bytree": 0.7, "subsample": 0.5, "bagging_freq": 1, "verbose": -1}
P_RANK = {**P_SCREEN, "colsample_bytree": 0.5, "subsample": 0.5, "metric": "auc"}
P_FINAL = {"objective": "binary", "metric": "auc", "learning_rate": 0.01, "max_depth": 6, "num_leaves": 63,
           "min_child_weight": 10, "min_data_in_leaf": 150, "reg_lambda": 0.5, "reg_alpha": 0.5,
           "colsample_bytree": 0.7, "subsample": 0.9, "bagging_freq": 1, "verbose": -1}

PREV_TEXT = ["NAME_CONTRACT_TYPE", "WEEKDAY_APPR_PROCESS_START", "NAME_CASH_LOAN_PURPOSE", "NAME_CONTRACT_STATUS",
             "NAME_PAYMENT_TYPE", "CODE_REJECT_REASON", "NAME_TYPE_SUITE", "NAME_CLIENT_TYPE", "NAME_GOODS_CATEGORY",
             "NAME_PORTFOLIO", "NAME_PRODUCT_TYPE", "CHANNEL_TYPE", "NAME_SELLER_INDUSTRY", "NAME_YIELD_GROUP",
             "PRODUCT_COMBINATION"]
CATEGORICAL = set()
CATEGORICAL |= {f"f108_{c}" for c in PREV_TEXT} | {f"f109_{c}" for c in PREV_TEXT}
CATEGORICAL |= {f"f{n}_{c}" for n in (509, 510) for c in ["CREDIT_ACTIVE", "CREDIT_CURRENCY", "CREDIT_TYPE"]}


def _is_cat(name):
    """His utils_cat.ALL: label-encoded text columns are given to LightGBM as categorical."""
    return name.startswith("f002_") or name in CATEGORICAL


def sel_dir(*sub):
    p = config.WORK_DIR.joinpath("selection", *sub)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _params(p):
    return {**p, "num_threads": config.N_THREADS, "seed": config.SEED}


def _label():
    return load_table("label")["TARGET"].to_numpy()


def app_features():
    return group_features("f001") + group_features("f002")


def _dataset(names, rows, sample=50_000):
    """Build a LightGBM Dataset straight from the feature files; the raw matrix is freed afterwards."""
    X = load_matrix(names, rows=rows)
    y = _label()[:len(X)]
    cats = [i for i, n in enumerate(names) if _is_cat(n)]
    d = lgb.Dataset(X, y, feature_name=[f"c{i}" for i in range(len(names))], categorical_feature=cats,
                    free_raw_data=True, params={"max_bin": 255, "bin_construct_sample_cnt": sample, "verbose": -1})
    d.construct()
    del X
    gc.collect()
    return d


def _importance(boosters, names):
    split = sum(b.feature_importance("split") for b in boosters)
    gain = sum(b.feature_importance("gain") for b in boosters)
    imp = pd.DataFrame({"feature": names, "split": split, "gain": gain})
    imp["split_n"] = imp["split"] / max(imp["split"].max(), 1)
    imp["gain_n"] = imp["gain"] / max(imp["gain"].max(), 1e-12)
    imp["total"] = imp["split_n"] + imp["gain_n"]
    return imp.sort_values("total", ascending=False).reset_index(drop=True)


def _train_imp(names, params, rounds=400, rows=ROWS_SCREEN):
    d = _dataset(names, rows)
    m = lgb.train(_params(params), d, rounds)
    imp = _importance([m], names)
    del m, d
    gc.collect()
    return imp


def _feature_order():
    """All features in a stable order (groups in name order) - keeps related features together."""
    return list(feature_index().keys())


# =============================================================================
# Round 1 - screening
# =============================================================================
def _round1_batches():
    groups = [g for g in list_groups() if g not in ("f001", "f002")]
    batches, cur, n = [], [], 0
    for g in groups:
        k = len(group_features(g))
        if cur and n + k > MAX_BATCH:
            batches.append(cur)
            cur, n = [], 0
        cur.append(g)
        n += k
    if cur:
        batches.append(cur)
    return batches


def round1(limit=None):
    app = app_features()
    batches = _round1_batches()
    if limit:
        batches = batches[:limit]
    print(f"Round 1: {len(batches)} batches (each tested together with {len(app)} application features)")
    for i, groups in enumerate(batches):
        out = sel_dir("round1") / f"batch_{i:03d}.csv"
        if out.exists():
            continue
        feats = [f for g in groups for f in group_features(g)]
        with timer(f"round 1 batch {i + 1}/{len(batches)}: {len(feats)} features ({groups[0]} ... {groups[-1]})"):
            imp = _train_imp(app + feats, P_SCREEN)
            imp = imp[imp["feature"].isin(set(feats))]
            imp.to_csv(out, index=False)
            print(f"    kept {(imp['split'] > 0).sum()} of {len(feats)}", flush=True)
    files = sorted(sel_dir("round1").glob("batch_*.csv"))
    imp = pd.concat([pd.read_csv(f) for f in files])
    surv = imp.loc[imp["split"] > 0, "feature"].tolist()
    pd.Series(surv, name="feature").to_csv(sel_dir() / "round1_survivors.csv", index=False)
    print(f"Round 1 finished: {len(surv):,} of {len(imp):,} features survive.")
    return surv


# =============================================================================
# Round 2 - ranking
# =============================================================================
def round2():
    out = sel_dir() / "ranking.csv"
    if out.exists():
        print("Round 2: already done, skipping")
        return pd.read_csv(out)
    app = app_features()
    order = {f: i for i, f in enumerate(_feature_order())}
    cand = sorted(pd.read_csv(sel_dir() / "round1_survivors.csv")["feature"], key=order.get)
    r = 0
    while len(cand) > MAX_FINAL:
        k = math.ceil(len(cand) / MAX_BATCH)
        chunks = np.array_split(np.array(cand, dtype=object), k)
        keep = []
        frac = max(0.5, MAX_FINAL / len(cand))      # top half (or a bit more in the last pass)
        print(f"Round 2, pass {r + 1}: {len(cand):,} candidates in {k} batches -> keep the top {frac:.0%} of each")
        for j, chunk in enumerate(chunks):
            f = sel_dir("round2") / f"pass{r}_batch{j:03d}.csv"
            if f.exists():
                imp = pd.read_csv(f)
            else:
                with timer(f"round 2 pass {r + 1} batch {j + 1}/{k}: {len(chunk)} features"):
                    imp = _train_imp(app + list(chunk), P_RANK)
                    imp = imp[imp["feature"].isin(set(chunk))]
                    imp.to_csv(f, index=False)
            keep += imp["feature"].head(math.ceil(len(chunk) * frac)).tolist()
        cand = sorted(keep, key=order.get)
        r += 1

    names = app + [c for c in cand if c not in set(app)]
    with timer(f"round 2 final ranking: {len(names)} features, 4-fold CV on all applicants"):
        d = _dataset(names, rows=None)
        y = _label()
        boosters, aucs = [], []
        skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=config.SEED)
        for tr, va in skf.split(np.zeros(len(y)), y):          # one fold at a time (saves memory)
            dtr, dva = d.subset(tr), d.subset(va)
            b = lgb.train(_params(P_RANK), dtr, num_boost_round=9999, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            aucs.append(b.best_score["valid_0"]["auc"])
            boosters.append(b)
            del dtr, dva
            gc.collect()
        auc = float(np.mean(aucs))
        imp = _importance(boosters, names)
    imp.to_csv(out, index=False)
    print(f"Round 2 finished: {len(imp):,} features ranked (CV AUC with all of them: {auc:.5f}).")
    return imp


# =============================================================================
# Round 3 - choose N, final model, submission
# =============================================================================
def _folds():
    f = sel_dir() / "folds.csv"
    if f.exists():
        fold = pd.read_csv(f)["fold"].to_numpy()
    else:
        y = _label()
        fold = np.zeros(len(y), int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
        for k, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
            fold[va] = k
        pd.DataFrame({KEY: train_ids(), "fold": fold}).to_csv(f, index=False)
    return [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(5)]


def run_top_n(n):
    """5-fold CV of his final LightGBM on the top-n ranked features; saves everything."""
    d_out = sel_dir("round3", f"top{n}")
    summ = d_out / "summary.json"
    if summ.exists():
        return json.loads(summ.read_text())
    names = pd.read_csv(sel_dir() / "ranking.csv")["feature"].head(n).tolist()
    y = _label()
    folds = _folds()
    X = load_matrix(names)
    cats = [i for i, c in enumerate(names) if _is_cat(c)]
    d = lgb.Dataset(X, y, feature_name=[f"c{i}" for i in range(len(names))], categorical_feature=cats,
                    free_raw_data=True, params={"max_bin": 255, "bin_construct_sample_cnt": 100_000, "verbose": -1})
    d.construct()
    del X                                   # free memory while training; reloaded for predictions
    gc.collect()
    with timer(f"round 3: top {n} features, 5-fold CV (learning rate 0.01)"):
        res = lgb.cv(_params(P_FINAL), d, num_boost_round=9999, folds=folds,
                     callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(500)],
                     return_cvbooster=True)
    boosters = res["cvbooster"].boosters
    best = res["cvbooster"].best_iteration
    del d
    gc.collect()
    X = load_matrix(names)
    oof = np.zeros(len(y))
    fold_auc = []
    for (tr, va), b in zip(folds, boosters):
        oof[va] = b.predict(X[va], num_iteration=best)
        fold_auc.append(roc_auc_score(y[va], oof[va]))
    del X
    gc.collect()
    Xt = load_matrix(names, "test")
    test_rank = np.zeros(len(Xt))
    for k, b in enumerate(boosters):
        test_rank += pd.Series(b.predict(Xt, num_iteration=best)).rank().to_numpy()   # his rank averaging
        b.save_model(str(d_out / f"model_fold{k + 1}.txt"), num_iteration=best)
    test_rank /= len(boosters)
    test_rank /= test_rank.max()
    pd.DataFrame({KEY: train_ids(), "TARGET": y, "oof": oof}).to_csv(d_out / "oof.csv", index=False)
    pd.DataFrame({KEY: test_ids(), "TARGET": test_rank}).to_csv(d_out / "test_pred.csv", index=False)
    _importance(boosters, names).to_csv(d_out / "importance.csv", index=False)
    summary = {"n_features": n, "cv_auc_mean": float(res["valid auc-mean"][-1]),
               "cv_auc_std": float(res["valid auc-stdv"][-1]), "fold_auc": [round(a, 5) for a in fold_auc],
               "oof_auc": float(roc_auc_score(y, oof)), "trees": int(best)}
    summ.write_text(json.dumps(summary, indent=1))
    print(f"    top {n}: CV AUC {summary['cv_auc_mean']:.5f} (+/- {summary['cv_auc_std']:.5f}), "
          f"{best} trees, folds {summary['fold_auc']}", flush=True)
    return summary


def round3(n_list=N_LIST):
    results = {n: run_top_n(n) for n in n_list}
    table = pd.DataFrame(results).T[["cv_auc_mean", "cv_auc_std", "oof_auc", "trees"]]
    best_auc = table["cv_auc_mean"].max()
    chosen = int(min(n for n in n_list if results[n]["cv_auc_mean"] >= best_auc - TIE))
    src = sel_dir("round3", f"top{chosen}") / "test_pred.csv"
    sub = pd.read_csv(src)
    sub[KEY] = sub[KEY].astype(int)
    sub.to_csv(sel_dir() / "submission.csv", index=False)
    (sel_dir() / "chosen.json").write_text(json.dumps({"chosen_n": chosen, **results[chosen]}, indent=1))
    print(table.round(5).to_string())
    print(f"Chosen: top {chosen} features (CV AUC {results[chosen]['cv_auc_mean']:.5f}). "
          f"Kaggle file: {sel_dir() / 'submission.csv'}")
    return table, chosen


# =============================================================================
# Optional - textbook refit: one model on ALL training applicants
# =============================================================================
def refit_full(n=None, scale=1.25):
    """
    Train ONE LightGBM on all 307,511 training applicants with the chosen top-N features.
    No data is left for early stopping, so the number of trees is fixed in advance:
    the CV best iteration x `scale` (more data -> slightly more trees; 1.25 = 5/4, since
    each fold model saw 4/5 of the data). Writes submission_refit.csv next to submission.csv.
    """
    chosen = json.loads((sel_dir() / "chosen.json").read_text())
    n = n or chosen["chosen_n"]
    info = json.loads((sel_dir("round3", f"top{n}") / "summary.json").read_text())
    trees = int(round(info["trees"] * scale))
    out = sel_dir("refit", f"top{n}")
    names = pd.read_csv(sel_dir() / "ranking.csv")["feature"].head(n).tolist()
    y = _label()
    X = load_matrix(names)
    cats = [i for i, c in enumerate(names) if _is_cat(c)]
    d = lgb.Dataset(X, y, feature_name=[f"c{i}" for i in range(len(names))], categorical_feature=cats,
                    free_raw_data=True, params={"max_bin": 255, "bin_construct_sample_cnt": 100_000, "verbose": -1})
    d.construct()
    del X
    gc.collect()
    with timer(f"refit: top {n} features, {trees} trees on all training applicants"):
        model = lgb.train(_params(P_FINAL), d, num_boost_round=trees)
    model.save_model(str(out / "model_full.txt"))
    _importance([model], names).to_csv(out / "importance.csv", index=False)
    Xt = load_matrix(names, "test")
    pred = model.predict(Xt)
    sub = pd.DataFrame({KEY: test_ids().astype(int), "TARGET": pred})
    sub.to_csv(sel_dir() / "submission_refit.csv", index=False)
    # how similar are the two submissions? (rank correlation)
    cv_sub = pd.read_csv(sel_dir() / "submission.csv")
    rho = pd.Series(pred).rank().corr(cv_sub["TARGET"].rank())
    (out / "summary.json").write_text(json.dumps({"n_features": n, "trees": trees, "scale": scale,
                                                  "rank_corr_with_cv_submission": float(rho)}, indent=1))
    print(f"    refit done: {trees} trees; rank correlation with the fold-average submission: {rho:.4f}")
    print(f"    Kaggle file: {sel_dir() / 'submission_refit.csv'}")


# =============================================================================
# Runner (each round in its own process -> memory is fully released between rounds)
# =============================================================================
def _run_in_subprocess(code_line, label):
    import os
    import subprocess
    import sys
    from pathlib import Path
    code = f"import warnings; warnings.filterwarnings('ignore'); import stage_d\n{code_line}"
    proc = subprocess.Popen([sys.executable, "-u", "-c", code], cwd=str(Path(__file__).parent),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Stage D failed in {label} (exit code {proc.returncode}). "
                           "Re-run the cell to continue: finished steps are skipped.")


def run_round1():
    _run_in_subprocess("stage_d.round1()", "round 1")


def run_round2():
    _run_in_subprocess("stage_d.round2()", "round 2")


def run_round3(n_list=N_LIST):
    for n in n_list:                       # one process per N
        _run_in_subprocess(f"stage_d.run_top_n({n})", f"round 3 (top {n})")
    _run_in_subprocess(f"stage_d.round3({tuple(n_list)!r})", "round 3 summary")


def run_refit(n=None, scale=1.25):
    _run_in_subprocess(f"stage_d.refit_full({n!r}, {scale!r})", "refit")
