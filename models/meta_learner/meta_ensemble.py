#!/usr/bin/env python
"""
Meta-learning ensemble over the six pretrained Home Credit base models.

Searches ALL 2**6 - 1 = 63 non-empty subsets of the base models. For each
subset it SOLVES optimal blend weights two ways:

  * auc   : non-negative weights on the simplex (sum to 1) that maximize the
            ROC AUC of the blended score  -- the literal "optimal weights".
  * logit : logistic-regression stacking (convex meta-learner) as a cross-check.

Every subset is scored by NESTED 5-fold cross-validation on the shared `fold`
column: weights are fit on 4 folds of OOF predictions and applied to the
held-out fold, so the reported AUC is leak-free and directly comparable to the
base models' own OOF AUCs. Because we SELECT the best of 63 subsets, nested CV
is what keeps that selection honest -- the naive "fit and score on the same
OOF" number is also reported so the optimism gap is visible.

The winning subset is refit on the full OOF and applied to the base models'
test predictions to produce a Kaggle submission.

Base models (keyed by SK_ID_CURR):
  CatBoost, LightGBM, XGBoost, NeuralNet, RandomForest, MoE(G3a soft gate)

Usage:
  python meta_ensemble.py                      # full run, method=auc
  python meta_ensemble.py --method logit
  python meta_ensemble.py --both               # run and compare both solvers
"""
from __future__ import annotations
import argparse, json, itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
TRAIN_PARQUET = ROOT / "feature-engineered data set" / "train_top600.parquet"

# model name -> (results subdir, oof column, test column)
BASE = {
    "CatBoost":     ("CatBoost Results",        "oof", "TARGET"),
    "LightGBM":     ("LightGBM Results",        "oof", "TARGET"),
    "XGBoost":      ("XGBoost Results",         "oof", "TARGET"),
    "NeuralNet":    ("neural_network_results",  "oof", "TARGET"),
    "RandomForest": ("RF Results",              "oof", "TARGET"),
    # MoE has no single `oof`; use the best-AUC variant as the canonical column.
    "MoE":          ("MoE Results", "G3a soft gate (flags + share missing)", "TARGET"),
}
MODELS = list(BASE.keys())
SEED = 42
N_RESTARTS = 4      # random simplex restarts for the AUC solver
FIT_SUBSAMPLE = 60000  # rows used to FIT auc-weights (eval is always full)

# ----------------------------------------------------------------------------
def load_data():
    """Return (oof DataFrame[models], y Series, fold Series, test DataFrame[models])."""
    base = pd.read_parquet(TRAIN_PARQUET, columns=["SK_ID_CURR", "TARGET", "fold"])
    base = base.set_index("SK_ID_CURR").sort_index()
    y, fold = base["TARGET"], base["fold"]

    oof = {}
    test = {}
    for m, (sub, ocol, tcol) in BASE.items():
        o = pd.read_csv(RESULTS / sub / "oof_predictions_train.csv").set_index("SK_ID_CURR")
        oof[m] = o[ocol].reindex(y.index)
        t = pd.read_csv(RESULTS / sub / "predictions_test.csv").set_index("SK_ID_CURR")
        test[m] = t[tcol]
    oof = pd.DataFrame(oof)
    test = pd.DataFrame(test).sort_index()

    assert not oof.isna().any().any(), "NaNs after aligning OOF on SK_ID_CURR"
    assert not test.isna().any().any(), "NaNs after aligning test on SK_ID_CURR"
    return oof, y, fold, test


def rank_normalize(P: np.ndarray) -> np.ndarray:
    """Column-wise rank transform to [0,1]. Blending ranks is scale-free and is
    what a rank metric (AUC) actually cares about; also de-sensitises the blend
    to each model's calibration. Used for the AUC-weight solver.

    Global ranks sliced to any row subset are monotone-equivalent to re-ranking
    within that subset, and AUC only depends on order -- so we rank ONCE on the
    full matrix and slice, instead of re-ranking inside the CV loop."""
    out = np.empty_like(P, dtype=float)
    n = P.shape[0]
    for j in range(P.shape[1]):
        order = P[:, j].argsort()
        r = np.empty(n)
        r[order] = np.arange(n)
        out[:, j] = r / (n - 1)
    return out


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC, ties ignored (fine as an optimizer objective; final
    reported numbers use sklearn roc_auc_score which handles ties)."""
    order = np.argsort(s, kind="stable")
    yy = y[order]
    n_pos = yy.sum(); n = len(yy); n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = np.arange(1, n + 1)[yy == 1].sum()
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


# ---- weight solvers ---------------------------------------------------------
def solve_weights_auc(R: np.ndarray, y: np.ndarray, seed: int = SEED):
    """Non-negative weights on the simplex maximizing AUC of R @ w, where R is
    already rank-normalized. Softmax reparam + Nelder-Mead, multiple restarts.
    Fits on a subsample for speed when R is large (weights are <=6-dim)."""
    k = R.shape[1]
    if k == 1:
        return np.array([1.0])
    if len(R) > FIT_SUBSAMPLE:
        idx = np.random.default_rng(seed).choice(len(R), FIT_SUBSAMPLE, replace=False)
        R, y = R[idx], y[idx]

    def neg_auc(z):
        w = np.exp(z - z.max()); w /= w.sum()
        return -fast_auc(y, R @ w)

    best_w, best = None, np.inf
    rng = np.random.default_rng(seed)
    starts = [np.zeros(k)] + [rng.normal(0, 1.0, k) for _ in range(N_RESTARTS)]
    for z0 in starts:
        res = minimize(neg_auc, z0, method="Nelder-Mead",
                       options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000))
        if res.fun < best:
            best = res.fun
            z = res.x; w = np.exp(z - z.max()); w /= w.sum()
            best_w = w
    return best_w


def blend_auc(R: np.ndarray, w: np.ndarray) -> np.ndarray:
    """R must already be rank-normalized."""
    return R @ w


def solve_weights_logit(P: np.ndarray, y: np.ndarray, seed: int = SEED):
    """Logistic-regression stacking. Returns (coef, intercept, scaler_stats)."""
    mu, sd = P.mean(0), P.std(0) + 1e-9
    Z = (P - mu) / sd
    lr = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    lr.fit(Z, y)
    return lr.coef_[0], lr.intercept_[0], (mu, sd)


def blend_logit(P: np.ndarray, params) -> np.ndarray:
    coef, intercept, (mu, sd) = params
    Z = (P - mu) / sd
    return Z @ coef + intercept  # monotone in prob => fine for AUC


# ---- evaluation -------------------------------------------------------------
def nested_cv(X: np.ndarray, y: np.ndarray, fold: np.ndarray, method: str):
    """Leak-free meta-OOF: fit weights on out-of-held-fold rows, predict held
    fold. X is the method-appropriate matrix (ranks for auc, raw probs for logit)."""
    meta = np.zeros(len(y))
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        if method == "auc":
            w = solve_weights_auc(X[tr], y[tr])
            meta[te] = blend_auc(X[te], w)
        else:
            params = solve_weights_logit(X[tr], y[tr])
            meta[te] = blend_logit(X[te], params)
    return roc_auc_score(y, meta), meta


def fit_full(X, y, method):
    if method == "auc":
        w = solve_weights_auc(X, y)
        return w, roc_auc_score(y, blend_auc(X, w))
    params = solve_weights_logit(X, y)
    return params, roc_auc_score(y, blend_logit(X, params))


# ---- driver -----------------------------------------------------------------
def run(method: str, oof, y, fold, test, out_dir: Path):
    yv, fv = y.values, fold.values
    # Both solvers operate on rank-normalized inputs: AUC is rank-based, and
    # rank features keep the logit stacker well-conditioned (raw probs are on
    # very different scales -- RF ~0.47 vs boosters ~0.2 -- which wrecks LR).
    Xall, Xtest = rank_normalize(oof.values), rank_normalize(test.values)
    rows = []
    t0 = time.time()
    subsets = [s for r in range(1, len(MODELS) + 1)
               for s in itertools.combinations(range(len(MODELS)), r)]
    for i, idx in enumerate(subsets, 1):
        names = [MODELS[j] for j in idx]
        X = Xall[:, idx]
        cv_auc, _ = nested_cv(X, yv, fv, method)
        _, insample = fit_full(X, yv, method)
        rows.append(dict(k=len(idx), models="+".join(names),
                         nested_cv_auc=cv_auc, insample_auc=insample,
                         optimism=insample - cv_auc))
        print(f"  [{i:2d}/63] {time.time()-t0:6.1f}s  cv={cv_auc:.5f}  {'+'.join(names)}", flush=True)
    lb = pd.DataFrame(rows).sort_values("nested_cv_auc", ascending=False).reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    lb.to_csv(out_dir / f"leaderboard_{method}.csv", index=False)

    best = lb.iloc[0]
    best_names = best["models"].split("+")
    bidx = [MODELS.index(n) for n in best_names]
    print(f"\n[{method}] BEST subset ({best['k']} models): {best['models']}")
    print(f"        nested-CV AUC = {best['nested_cv_auc']:.5f}   "
          f"(in-sample {best['insample_auc']:.5f}, optimism {best['optimism']:+.5f})")

    # refit winner on full OOF, apply to test
    Xfull = Xall[:, bidx]
    fitted, _ = fit_full(Xfull, yv, method)
    Xtest_sub = Xtest[:, bidx]
    if method == "auc":
        weights = dict(zip(best_names, [round(float(x), 4) for x in fitted]))
        test_score = blend_auc(Xtest_sub, fitted)
        print("        optimal weights:", weights)
    else:
        coef, intercept, (mu, sd) = fitted
        weights = dict(standardized_coef=dict(zip(best_names, [round(float(x), 4) for x in coef])),
                       intercept=round(float(intercept), 4))
        test_score = blend_logit(Xtest_sub, fitted)
        print("        stacking coef:", weights["standardized_coef"])

    sub = pd.DataFrame({"SK_ID_CURR": test.index,
                        "TARGET": (test_score - test_score.min()) /
                                  (test_score.max() - test_score.min())})
    sub.to_csv(out_dir / f"meta_submission_{method}.csv", index=False)
    json.dump(dict(method=method, best_subset=best_names,
                   nested_cv_auc=float(best["nested_cv_auc"]),
                   insample_auc=float(best["insample_auc"]),
                   weights=weights, n_restarts=N_RESTARTS, seed=SEED),
              open(out_dir / f"meta_best_{method}.json", "w"), indent=2)
    return lb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["auc", "logit"], default="auc")
    ap.add_argument("--both", action="store_true")
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    args = ap.parse_args()

    print("Loading aligned OOF + test predictions ...")
    oof, y, fold, test = load_data()
    print(f"  OOF {oof.shape}, test {test.shape}, positive rate {y.mean():.4f}")
    print("  individual OOF AUC:")
    for m in MODELS:
        print(f"    {m:14s} {roc_auc_score(y, oof[m]):.5f}")
    out_dir = Path(args.out_dir)

    methods = ["auc", "logit"] if args.both else [args.method]
    boards = {}
    for meth in methods:
        print(f"\n=== searching 63 subsets  (method={meth}) ===")
        boards[meth] = run(meth, oof, y, fold, test, out_dir)

    # top-10 preview of the primary method
    prim = methods[0]
    print(f"\nTop 10 subsets ({prim}):")
    print(boards[prim].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
