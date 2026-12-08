"""
Step 2.1 - Two-stage mixture of experts on the top-N feature set (N = 600).

Stage 1  Experts (LightGBM, ONODERA's final settings, the same 5 folds):
           expert 0  global model   -> reused from Round 3 (out-of-fold predictions + fold models)
           expert A  trained only on applicants WITH bureau history   (segment A)
           expert B  trained only on applicants WITHOUT bureau history (segment B)
         Every expert predicts ALL validation applicants -> out-of-fold p0, pA, pB for everyone.
Stage 2  Ways of combining them:
           G0  global only (benchmark)
           G1  hard gate      : segment A -> pA, segment B -> pB
           G2  constant blend : g0*p0 + gA*pA + gB*pB with the same weights for everyone
           G3  soft gate      : weights = softmax(W z + b) from 7 applicant descriptors z
           (optional) G3a: flags + share of missing features;  G3d: G3 + expert disagreement
         Gate: multinomial-logistic, fitted on the log-loss of the BLENDED probability vs TARGET,
         L2 on W only (intercepts unpenalised), lambda chosen by 5-fold CV (10^-6 ... 10^6).

Everything is saved in WORK_DIR/moe; finished steps are skipped when re-run.
"""
import gc
import json
import re

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

import config
from common import timer
from final_model import final_dir, load_top_n
from stage_d import P_FINAL, _params, sel_dir

N = 600
LAMBDAS = [10.0 ** k for k in range(-6, 7)]            # 1e-6 ... 1e6
EXPERTS = ["global", "A", "B"]
GATE_INPUTS = ["has_bureau", "has_prev", "bureau_completeness", "prev_completeness",
               "behavioral_completeness", "ext_source_count", "ext_sources_mean"]


def moe_dir(*sub):
    p = config.WORK_DIR.joinpath("moe", *sub)
    p.mkdir(parents=True, exist_ok=True)
    return p


# =============================================================================
# Data, segments and gate inputs (all from the top-N features)
# =============================================================================
def _feature_info(n):
    info = pd.read_csv(final_dir() / f"features_top{n}.csv")
    return info["feature"].tolist(), [i for i, c in enumerate(info["categorical"]) if c]


def _blocks(feats):
    """Feature blocks by the script that created them."""
    return {
        "bureau": [f for f in feats if re.match(r"f5\d\d_", f)],                      # f501-f510
        "prev": [f for f in feats if re.match(r"f1\d\d_", f) or f.startswith("f702_")],
        "behavioral": [f for f in feats if re.match(r"f[234]\d\d_", f)],              # POS, installments, card
    }


def describe_applicants(df, feats):
    """Segment flag + the 7 gate inputs (+ extras for the optional gates)."""
    b = _blocks(feats)
    for need in ["f702_prev_y_mean", "f001_EXT_SOURCES_mean",
                 "f001_EXT_SOURCE_1", "f001_EXT_SOURCE_2", "f001_EXT_SOURCE_3"]:
        if need not in df.columns:
            raise KeyError(f"{need} is not among the selected features; it is needed for the gate inputs")
    z = pd.DataFrame(index=df.index)
    notna = lambda cols: df[cols].notna().to_numpy()
    z["has_bureau"] = notna(b["bureau"]).any(axis=1).astype(float)
    z["has_prev"] = df["f702_prev_y_mean"].notna().astype(float)
    z["bureau_completeness"] = notna(b["bureau"]).mean(axis=1)
    z["prev_completeness"] = notna(b["prev"]).mean(axis=1)
    z["behavioral_completeness"] = notna(b["behavioral"]).mean(axis=1)
    z["ext_source_count"] = notna(["f001_EXT_SOURCE_1", "f001_EXT_SOURCE_2", "f001_EXT_SOURCE_3"]).sum(axis=1).astype(float)
    z["ext_sources_mean"] = df["f001_EXT_SOURCES_mean"].fillna(df["f001_EXT_SOURCES_mean"].mean())
    z["share_missing"] = df[feats].isna().to_numpy().mean(axis=1)          # for gate G3a
    return z


# =============================================================================
# Stage 1 - experts
# =============================================================================
def _folds(train):
    fold = train["fold"].to_numpy()
    return fold, sorted(np.unique(fold))


def _expert_done(name):
    return (moe_dir(f"expert_{name}") / "summary.json").exists()


def train_global(n=N):
    """Expert 0 = the Round-3 model: reuse its out-of-fold predictions; recompute TEST predictions
    as averaged probabilities (the saved test_pred.csv holds rank averages, which cannot be blended)."""
    out = moe_dir("expert_global")
    if _expert_done("global"):
        print("expert global: already done, skipping")
        return
    feats, _ = _feature_info(n)
    r3 = sel_dir("round3", f"top{n}")
    oof = pd.read_csv(r3 / "oof.csv")
    test = load_top_n(n, "test")
    Xt = test[feats].to_numpy(dtype=np.float32)
    with timer("expert global: test probabilities from the 5 Round-3 fold models"):
        p = np.zeros(len(Xt))
        files = sorted(r3.glob("model_fold*.txt"))
        for f in files:
            p += lgb.Booster(model_file=str(f)).predict(Xt) / len(files)
    pd.DataFrame({"SK_ID_CURR": oof["SK_ID_CURR"], "p": oof["oof"]}).to_csv(out / "oof.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": test["SK_ID_CURR"], "p": p}).to_csv(out / "test.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"expert": "global", "source": str(r3)}, indent=1))
    print("    expert global: saved")


def train_expert(seg, n=N):
    """Expert A (seg='A', has bureau) or B (seg='B', no bureau): trained only on its segment,
    early stopping on its segment's validation applicants, predicts ALL applicants."""
    out = moe_dir(f"expert_{seg}")
    if _expert_done(seg):
        print(f"expert {seg}: already done, skipping")
        return
    feats, cats = _feature_info(n)
    train = load_top_n(n, "train")
    test = load_top_n(n, "test")
    y = train["TARGET"].to_numpy()
    fold, ks = _folds(train)
    has_b = describe_applicants(train, feats)["has_bureau"].to_numpy() == 1
    in_seg = has_b if seg == "A" else ~has_b
    X = train[feats].to_numpy(dtype=np.float32)
    Xt = test[feats].to_numpy(dtype=np.float32)
    ids, test_ids = train["SK_ID_CURR"].to_numpy(), test["SK_ID_CURR"].to_numpy()
    del train, test
    gc.collect()
    print(f"expert {seg}: {in_seg.sum():,} of {len(y):,} training applicants "
          f"({in_seg.mean():.1%}), default rate {y[in_seg].mean():.1%}")

    d_all = lgb.Dataset(X, y, feature_name=[f"c{i}" for i in range(len(feats))], categorical_feature=cats,
                        free_raw_data=False,
                        params={"max_bin": 255, "bin_construct_sample_cnt": 100_000, "verbose": -1})
    d_all.construct()
    for k in ks:
        f_k = out / f"fold{k}.npz"
        if f_k.exists():
            continue
        tr = np.flatnonzero((fold != k) & in_seg)
        va_seg = np.flatnonzero((fold == k) & in_seg)
        va_all = np.flatnonzero(fold == k)
        with timer(f"expert {seg}, fold {k + 1}/{len(ks)}: train {len(tr):,}, early stopping on {len(va_seg):,}"):
            m = lgb.train(_params(P_FINAL), d_all.subset(tr), num_boost_round=9999,
                          valid_sets=[d_all.subset(va_seg)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
        p_va = m.predict(X[va_all], num_iteration=m.best_iteration)
        p_te = m.predict(Xt, num_iteration=m.best_iteration)
        auc_seg = roc_auc_score(y[va_seg], m.predict(X[va_seg], num_iteration=m.best_iteration))
        imp = m.feature_importance("gain", iteration=m.best_iteration)
        np.savez(f_k, va_idx=va_all, p_va=p_va, p_te=p_te, imp=imp,
                 best=m.best_iteration, auc_seg=auc_seg)
        m.save_model(str(out / f"model_fold{k}.txt"), num_iteration=m.best_iteration)
        print(f"    {m.best_iteration} trees, AUC on its own segment: {auc_seg:.5f}", flush=True)
        del m
        gc.collect()

    oof = np.full(len(y), np.nan)
    p_test = np.zeros(len(Xt))
    imp = np.zeros(len(feats))
    best, aucs = [], []
    for k in ks:
        z = np.load(out / f"fold{k}.npz")
        oof[z["va_idx"]] = z["p_va"]
        p_test += z["p_te"] / len(ks)
        imp += z["imp"]
        best.append(int(z["best"]))
        aucs.append(float(z["auc_seg"]))
    pd.DataFrame({"SK_ID_CURR": ids, "p": oof}).to_csv(out / "oof.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": test_ids, "p": p_test}).to_csv(out / "test.csv", index=False)
    (pd.DataFrame({"feature": feats, "gain": imp}).sort_values("gain", ascending=False)
       .to_csv(out / "importance.csv", index=False))
    (out / "summary.json").write_text(json.dumps(
        {"expert": seg, "n_train_segment": int(in_seg.sum()), "trees": best,
         "fold_auc_own_segment": [round(a, 5) for a in aucs]}, indent=1))
    print(f"expert {seg}: done; AUC on its own segment per fold {[round(a, 4) for a in aucs]}")


# =============================================================================
# Stage 2 - gates
# =============================================================================
def _fit_gate(Z, P, y, lam, theta0=None):
    """
    Multinomial-logistic gate with expert 0 (global) as reference:
        logit_0 = 0,  logit_k = Z @ W_k + b_k  (k = A, B)
        g = softmax(logits),  p = sum_k g_k * P_k
    minimise  sum_i logloss(y_i, p_i) + lam/2 * ||W||^2   (intercepts b not penalised).
    Returns (W, b) with W shape (K-1, D).
    """
    n, D = Z.shape
    K = P.shape[1]
    eps = 1e-7

    def unpack(theta):
        W = theta[:(K - 1) * D].reshape(K - 1, D)
        b = theta[(K - 1) * D:]
        return W, b

    def f(theta):
        W, b = unpack(theta)
        logits = np.zeros((n, K))
        logits[:, 1:] = Z @ W.T + b
        logits -= logits.max(axis=1, keepdims=True)
        g = np.exp(logits)
        g /= g.sum(axis=1, keepdims=True)
        p = np.clip((g * P).sum(axis=1), eps, 1 - eps)
        loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum() + lam / 2 * (W ** 2).sum()
        dp = (p - y) / (p * (1 - p))                          # d loss / d p
        dlog = dp[:, None] * g * (P - p[:, None])             # d loss / d logit_k
        gW = dlog[:, 1:].T @ Z + lam * W
        gb = dlog[:, 1:].sum(axis=0)
        return loss, np.concatenate([gW.ravel(), gb])

    theta0 = np.zeros((K - 1) * (D + 1)) if theta0 is None else theta0
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    return unpack(res.x)


def _gate_weights(Z, W, b):
    n = len(Z)
    logits = np.zeros((n, W.shape[0] + 1))
    logits[:, 1:] = Z @ W.T + b
    logits -= logits.max(axis=1, keepdims=True)
    g = np.exp(logits)
    return g / g.sum(axis=1, keepdims=True)


def _standardise(Ztr, Zother):
    mu, sd = Ztr.mean(axis=0), Ztr.std(axis=0)
    sd[sd == 0] = 1.0
    return (Ztr - mu) / sd, [(z - mu) / sd for z in Zother]


def _cv_gate(Z, P, y, fold, ks, lam):
    """5-fold CV of one gate setting -> (fold AUCs, out-of-fold blended p, out-of-fold weights)."""
    p_oof = np.zeros(len(y))
    g_oof = np.zeros_like(P)
    aucs = []
    for k in ks:
        tr, va = fold != k, fold == k
        if Z.shape[1]:
            Ztr, (Zva,) = _standardise(Z[tr], [Z[va]])
        else:
            Ztr, Zva = Z[tr], Z[va]
        W, b = _fit_gate(Ztr, P[tr], y[tr], lam)
        g = _gate_weights(Zva, W, b)
        p_oof[va] = (g * P[va]).sum(axis=1)
        g_oof[va] = g
        aucs.append(roc_auc_score(y[va], p_oof[va]))
    return aucs, p_oof, g_oof


def _fit_final_gate(Z, P, y, Zt, Pt, lam):
    if Z.shape[1]:
        Zs, (Zts,) = _standardise(Z, [Zt])
    else:
        Zs, Zts = Z, Zt
    W, b = _fit_gate(Zs, P, y, lam)
    g_test = _gate_weights(Zts, W, b)
    return (g_test * Pt).sum(axis=1), g_test, W, b


def _load_expert_preds(ids, test_ids):
    P, Pt = [], []
    for e in EXPERTS:
        d = moe_dir(f"expert_{e}")
        o = pd.read_csv(d / "oof.csv").set_index("SK_ID_CURR")["p"].reindex(ids).to_numpy()
        t = pd.read_csv(d / "test.csv").set_index("SK_ID_CURR")["p"].reindex(test_ids).to_numpy()
        if np.isnan(o).any() or np.isnan(t).any():
            raise ValueError(f"expert {e} has missing predictions - re-run its training")
        P.append(o)
        Pt.append(t)
    return np.column_stack(P), np.column_stack(Pt)


def fit_gates(n=N, optional=True):
    """G0-G3 (+ optional G3a, G3d): CV AUC, per-segment AUC, lambda curve, gate weights, Kaggle files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from evaluation import SERIES, INK, MUTED, GRID

    feats, _ = _feature_info(n)
    train = load_top_n(n, "train")
    test = load_top_n(n, "test")
    y = train["TARGET"].to_numpy()
    fold, ks = _folds(train)
    ztr = describe_applicants(train, feats)
    zte = describe_applicants(test, feats)
    ids, test_ids = train["SK_ID_CURR"].to_numpy(), test["SK_ID_CURR"].to_numpy()
    del train, test
    gc.collect()
    P, Pt = _load_expert_preds(ids, test_ids)
    segA = ztr["has_bureau"].to_numpy() == 1
    segA_t = zte["has_bureau"].to_numpy() == 1
    out = moe_dir()

    def fold_aucs(p):
        return [roc_auc_score(y[fold == k], p[fold == k]) for k in ks]

    results, oof_preds, test_preds = {}, {}, {}

    # G0 global only, G1 hard gate
    oof_preds["G0 global only"], test_preds["G0 global only"] = P[:, 0], Pt[:, 0]
    oof_preds["G1 hard gate"] = np.where(segA, P[:, 1], P[:, 2])
    test_preds["G1 hard gate"] = np.where(segA_t, Pt[:, 1], Pt[:, 2])

    # G2 constant blend: intercepts only
    Z0, Zt0 = np.zeros((len(y), 0)), np.zeros((len(Pt), 0))
    _, p2, _ = _cv_gate(Z0, P, y, fold, ks, 0.0)
    oof_preds["G2 constant blend"] = p2
    test_preds["G2 constant blend"], g2, _, _ = _fit_final_gate(Z0, P, y, Zt0, Pt, 0.0)

    # soft gates: lambda by 5-fold CV
    disagree = lambda Pm: np.column_stack([abs(Pm[:, 0] - Pm[:, 1]), abs(Pm[:, 0] - Pm[:, 2]), abs(Pm[:, 1] - Pm[:, 2])])
    gates = {"G3 soft gate": (ztr[GATE_INPUTS].to_numpy(), zte[GATE_INPUTS].to_numpy())}
    if optional:
        cols_a = ["has_bureau", "has_prev", "share_missing"]
        gates["G3a soft gate (flags + share missing)"] = (ztr[cols_a].to_numpy(), zte[cols_a].to_numpy())
        gates["G3d soft gate (+ expert disagreement)"] = (
            np.column_stack([ztr[GATE_INPUTS].to_numpy(), disagree(P)]),
            np.column_stack([zte[GATE_INPUTS].to_numpy(), disagree(Pt)]))
    lam_curves, gate_info = {}, {}
    for name, (Z, Zt) in gates.items():
        with timer(f"{name}: lambda search over {len(LAMBDAS)} values x {len(ks)} folds"):
            curve = []
            best = (-1, None, None, None)
            for lam in LAMBDAS:
                aucs, p_oof, g_oof = _cv_gate(Z, P, y, fold, ks, lam)
                curve.append((lam, float(np.mean(aucs)), float(np.std(aucs))))
                if np.mean(aucs) > best[0]:
                    best = (np.mean(aucs), lam, p_oof, g_oof)
        lam_curves[name] = pd.DataFrame(curve, columns=["lambda", "cv_auc_mean", "cv_auc_std"])
        _, lam_best, p_oof, g_oof = best
        oof_preds[name] = p_oof
        test_preds[name], g_test, W, b = _fit_final_gate(Z, P, y, Zt, Pt, lam_best)
        gate_info[name] = {"lambda": lam_best, "g_oof": g_oof, "W": W, "b": b}
        print(f"    best lambda = {lam_best:g}", flush=True)

    # results table
    rows = []
    for name, p in oof_preds.items():
        fa = fold_aucs(p)
        rows.append({"variant": name, "cv_auc_mean": np.mean(fa), "cv_auc_std": np.std(fa),
                     "oof_auc_pooled": roc_auc_score(y, p),
                     "auc_segment_A": roc_auc_score(y[segA], p[segA]),
                     "auc_segment_B": roc_auc_score(y[~segA], p[~segA]),
                     "lambda": gate_info.get(name, {}).get("lambda", np.nan)})
    table = pd.DataFrame(rows)
    table.to_csv(out / "results.csv", index=False)
    pd.DataFrame({"SK_ID_CURR": ids, **{k: v for k, v in oof_preds.items()}}).to_csv(out / "oof_all.csv", index=False)
    for name, p in test_preds.items():
        tag = name.split()[0]
        pd.DataFrame({"SK_ID_CURR": test_ids.astype(int), "TARGET": p}).to_csv(
            out / f"submission_{tag}.csv", index=False)

    # expert-level AUC on each segment (does the specialist beat the global model on its own segment?)
    exp_rows = []
    for j, e in enumerate(EXPERTS):
        exp_rows.append({"expert": e, "auc_all": roc_auc_score(y, P[:, j]),
                         "auc_segment_A": roc_auc_score(y[segA], P[segA, j]),
                         "auc_segment_B": roc_auc_score(y[~segA], P[~segA, j])})
    experts = pd.DataFrame(exp_rows)
    experts.to_csv(out / "experts_auc.csv", index=False)

    # gate behaviour (main soft gate)
    g = gate_info["G3 soft gate"]["g_oof"]
    weights = pd.DataFrame({"segment": np.where(segA, "A (has bureau)", "B (no bureau)"),
                            "w_global": g[:, 0], "w_expert_A": g[:, 1], "w_expert_B": g[:, 2]})
    w_seg = weights.groupby("segment").mean()
    w_seg.to_csv(out / "gate_weights_by_segment.csv")
    W = gate_info["G3 soft gate"]["W"]
    coef = pd.DataFrame(W.T, index=GATE_INPUTS, columns=["vs_global: expert A", "vs_global: expert B"])
    coef.to_csv(out / "gate_coefficients.csv")

    # top features per expert
    top = {}
    for e in ["A", "B"]:
        top[e] = pd.read_csv(moe_dir(f"expert_{e}") / "importance.csv")["feature"].head(15).tolist()
    pd.DataFrame(top).to_csv(out / "top15_features_expert_A_vs_B.csv", index_label="rank")

    # plots: lambda curve, weights vs bureau completeness
    def style(ax, title, xlabel, ylabel):
        ax.set_title(title, color=INK, loc="left", fontsize=11)
        ax.set_xlabel(xlabel, color=INK)
        ax.set_ylabel(ylabel, color=INK)
        ax.grid(color=GRID, linewidth=0.8)
        ax.tick_params(colors=MUTED)
        for s in ax.spines.values():
            s.set_visible(False)
        leg = ax.legend(frameon=False, fontsize=8)
        if leg:
            for t in leg.get_texts():
                t.set_color(INK)

    fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
    for i, (name, c) in enumerate(lam_curves.items()):
        ax.plot(c["lambda"], c["cv_auc_mean"], color=SERIES[i], linewidth=2, marker="o", markersize=4, label=name)
    ax.set_xscale("log")
    style(ax, "Soft gate: 5-fold CV ROC AUC vs L2 penalty", "lambda (L2 penalty on gate weights)", "CV ROC AUC")
    fig.tight_layout()
    fig.savefig(out / "lambda_curve.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    bc = ztr["bureau_completeness"].to_numpy()
    bins = pd.cut(bc[segA], bins=np.linspace(0, 1, 11), include_lowest=True)
    wb = pd.DataFrame(g[segA], columns=["global", "expert A", "expert B"]).groupby(bins, observed=True).mean()
    mid = [iv.mid for iv in wb.index]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
    for i, col in enumerate(wb.columns):
        ax.plot(mid, wb[col], color=SERIES[i], linewidth=2, marker="o", markersize=4, label=f"weight on {col}")
    ax.set_ylim(0, 1)
    style(ax, "Soft gate (segment A): average weight vs bureau completeness",
          "bureau completeness (share of bureau features present)", "average gate weight")
    fig.tight_layout()
    fig.savefig(out / "gate_weights_vs_bureau_completeness.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    for name, c in lam_curves.items():
        c.to_csv(out / f"lambda_curve_{name.split()[0]}.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nResults (5-fold CV ROC AUC):")
    print(table.round(5).to_string(index=False))
    print("\nEach expert's AUC (out-of-fold):")
    print(experts.round(5).to_string(index=False))
    print("\nSoft gate G3 - average weights by segment:")
    print(w_seg.round(3).to_string())
    print(f"\nSaved in {out}: results.csv, experts_auc.csv, gate_*.csv, plots, submission_G1/G2/G3*.csv")
    return table


# =============================================================================
# Runners (each step in its own process)
# =============================================================================
def _run(code_line, label):
    from stage_d import _run_in_subprocess
    _run_in_subprocess(f"import moe\n{code_line}", label)


def run_experts(n=N):
    _run(f"moe.train_global({n})", "expert global")
    _run(f"moe.train_expert('B', {n})", "expert B")
    _run(f"moe.train_expert('A', {n})", "expert A")


def run_gates(n=N, optional=True):
    _run(f"moe.fit_gates({n}, {optional})", "gates")
