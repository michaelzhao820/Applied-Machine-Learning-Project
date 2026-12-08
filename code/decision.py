"""
Step 2.2: from a risk score to lending decisions.

    import decision as dc
    dc.calibrate()     # Part 1: calibrate the LightGBM probabilities (reliability curves, ECE, Brier, log-loss)
    dc.optimize()      # Parts 2-3: loss matrix + optimal approve / decline / review for the test batch

Part 1  Calibration (training applicants, out-of-fold)
    Logistic regression on the log-odds of the Round-3 out-of-fold probability:  P(default) = sigmoid(a*z + b).
    Fitted on 4 folds and applied to the 5th (for the curves and metrics), then refitted on all
    training applicants and applied to the test probabilities = average PROBABILITY of the 5 Round-3
    fold models (taken from work/moe/expert_global/test.csv if it exists, otherwise computed here).
    Note: round3/top600/test_pred.csv holds rank averages (for Kaggle), not probabilities.

Part 2  Loss matrix (test applicants), course style, for applicant i:
                    Approve        Decline        Review
        Repays      0              m_i * C_i      c_R
        Defaults    L * C_i        0              c_R
    C_i = AMT_CREDIT,  L = 0.55 (Bijak & Thomas),  c_R = 2% of the median training loan,
    m_i = g_i - 0.03   (g_i = gross margin = mean repayment multiple - 1 of Home Credit's past approved
                        cash loans with a similar loan/instalment ratio (20 equal-count bins);
                        revolving loans: mean multiple of past consumer loans - 1;  0.03 = funding cost)
    Expected cost:  approve = p_i L C_i,  decline = (1 - p_i) m_i C_i,  review = c_R.

Part 3  Optimization (the test set = one monthly batch of N applicants)
    min  sum_i  approve_i * x_iA + decline_i * x_iD + c_R * x_iR
    s.t. x_iA + x_iD + x_iR = 1,   x in {0,1}
         sum_i x_iR                              <= K * N            (review capacity, K = 5%)
         sum_i C_i (x_iA + (1 - p_i) x_iR)       <= B                (lending budget; reviewed good payers get the loan)
    B = 80% of the capital the unconstrained policy (cheapest action per applicant) would lend.
    Solved exactly with scipy.optimize.milp (HiGHS). The LP relaxation gives the shadow prices
    (value of one more review slot, value of one more unit of capital), from which the decision
    thresholds are read off.

Outputs: WORK_DIR/decision/
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import config
from common import read_csv

N = 600                      # LightGBM top-600 model (Round 3)
LGD = 0.55                   # loss given default
C_FUND = 0.03                # funding cost, share of the loan
REVIEW_SHARE = 0.02          # review cost = 2% of the median training loan
K = 0.05                     # review capacity: share of the batch
B_SHARE = 0.80               # lending budget: share of what the unconstrained policy would lend
N_MARGIN_BINS = 20           # equal-count bins of loan/instalment ratio (past cash loans)
N_CALIB_BINS = 20            # equal-count bins for the reliability curve and ECE
EPS = 1e-6

ACTIONS = ["approve", "decline", "review"]
SERIES = ["#257de0", "#f47230", "#00b894"]       # same palette as evaluation.py
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def out_dir():
    p = config.WORK_DIR / "decision"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, loc="left", fontsize=12)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    leg = ax.legend(frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK)


# =============================================================================
# Part 1: calibration
# =============================================================================
def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _fit_calibrator(p, y):
    lr = LogisticRegression(C=np.inf, solver="lbfgs")             # no penalty
    lr.fit(_logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def _apply_calibrator(p, a, b):
    return 1 / (1 + np.exp(-(a * _logit(p) + b)))


def reliability_table(p, y, n_bins=N_CALIB_BINS):
    """Equal-count bins: mean predicted probability vs actual default rate."""
    order = np.argsort(p, kind="stable")
    rows = []
    for idx in np.array_split(order, n_bins):
        rows.append((len(idx), p[idx].mean(), y[idx].mean()))
    return pd.DataFrame(rows, columns=["n", "predicted", "actual"])


def ece(p, y, n_bins=N_CALIB_BINS):
    t = reliability_table(p, y, n_bins)
    return float((t["n"] / t["n"].sum() * (t["actual"] - t["predicted"]).abs()).sum())


def _metrics(p, y):
    return {"ECE": ece(p, y), "Brier": brier_score_loss(y, p), "log_loss": log_loss(y, p),
            "ROC_AUC": roc_auc_score(y, p), "mean_predicted": float(p.mean()), "default_rate": float(y.mean())}


def test_probabilities(n=N):
    """Average probability of the 5 Round-3 fold models on the test applicants."""
    saved = config.WORK_DIR / "moe" / "expert_global" / "test.csv"
    if saved.exists() and n == N:
        return pd.read_csv(saved).rename(columns={"p": "p_raw"})
    import lightgbm as lgb
    from final_model import load_top_n
    feats = pd.read_csv(config.WORK_DIR / "final" / f"features_top{n}.csv")["feature"].tolist()
    test = load_top_n(n, "test")
    Xt = test[feats].to_numpy(dtype=np.float32)
    files = sorted((config.WORK_DIR / "selection" / "round3" / f"top{n}").glob("model_fold*.txt"))
    p = sum(lgb.Booster(model_file=str(f)).predict(Xt) for f in files) / len(files)
    return pd.DataFrame({"SK_ID_CURR": test["SK_ID_CURR"].to_numpy(), "p_raw": p})


def calibrate(n=N):
    r3 = config.WORK_DIR / "selection" / "round3" / f"top{n}"
    oof = pd.read_csv(r3 / "oof.csv")
    folds = pd.read_csv(config.WORK_DIR / "selection" / "folds.csv")
    d = oof.merge(folds, on="SK_ID_CURR")
    p, y, f = d["oof"].to_numpy(), d["TARGET"].to_numpy(), d["fold"].to_numpy()

    # out-of-fold calibration (fit on 4 folds, apply to the 5th)
    p_cal = np.empty_like(p)
    coefs = []
    for k in np.unique(f):
        a, b = _fit_calibrator(p[f != k], y[f != k])
        p_cal[f == k] = _apply_calibrator(p[f == k], a, b)
        coefs.append({"fold": int(k), "a (slope)": a, "b (intercept)": b})

    res = pd.DataFrame({"before": _metrics(p, y), "after": _metrics(p_cal, y)})
    print(f"Calibration of the LightGBM top-{n} probabilities ({len(y):,} training applicants, out-of-fold)\n")
    print(res.round(5).to_string())
    print("\nCalibrator per fold (P = sigmoid(a * logit(p) + b); a = 1, b = 0 means 'no change'):")
    print(pd.DataFrame(coefs).round(4).to_string(index=False))

    # final calibrator on all training applicants -> test probabilities
    a, b = _fit_calibrator(p, y)
    te = test_probabilities(n)
    te["p_cal"] = _apply_calibrator(te["p_raw"].to_numpy(), a, b)
    te.to_csv(out_dir() / "test_calibrated.csv", index=False)
    print(f"\nFinal calibrator (all training applicants): a = {a:.4f}, b = {b:.4f}")
    print(f"Test set: mean predicted default {te['p_raw'].mean():.4f} (raw) -> {te['p_cal'].mean():.4f} (calibrated); "
          f"training default rate {y.mean():.4f}")

    # save tables + reliability plot
    res.to_csv(out_dir() / "calibration_metrics.csv")
    pd.DataFrame(coefs).to_csv(out_dir() / "calibration_coefficients.csv", index=False)
    (out_dir() / "calibrator.json").write_text(json.dumps({"a": a, "b": b}, indent=1))
    t_raw, t_cal = reliability_table(p, y), reliability_table(p_cal, y)
    pd.concat({"before": t_raw, "after": t_cal}, axis=1).to_csv(out_dir() / "reliability_table.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.2, 6), dpi=110)
    top = max(t_raw[["predicted", "actual"]].max().max(), t_cal[["predicted", "actual"]].max().max()) * 1.05
    ax.plot([0, top], [0, top], linestyle=(0, (4, 4)), color=MUTED, linewidth=1, label="Perfectly calibrated")
    ax.plot(t_raw["predicted"], t_raw["actual"], "-o", color=SERIES[0], linewidth=2, markersize=5,
            label=f"Before (ECE = {res.loc['ECE', 'before']:.4f})")
    ax.plot(t_cal["predicted"], t_cal["actual"], "-o", color=SERIES[1], linewidth=2, markersize=5,
            label=f"After (ECE = {res.loc['ECE', 'after']:.4f})")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal")
    _style(ax, f"Reliability curve (out-of-fold, {N_CALIB_BINS} equal-count bins)",
           "Mean predicted probability of default", "Actual default rate")
    fig.tight_layout()
    fig.savefig(out_dir() / "reliability_curve.png", dpi=200, bbox_inches="tight")
    plt.show()
    print(f"\nSaved in {out_dir()}")
    return res


# =============================================================================
# Part 2: loss matrix
# =============================================================================
def margin_table(n_bins=N_MARGIN_BINS):
    """Repayment multiple (CNT_PAYMENT * AMT_ANNUITY / AMT_CREDIT) of Home Credit's past approved loans."""
    pa = read_csv("previous_application",
                  usecols=["NAME_CONTRACT_TYPE", "NAME_CONTRACT_STATUS", "AMT_CREDIT", "AMT_ANNUITY", "CNT_PAYMENT"])
    pa = pa[(pa["NAME_CONTRACT_STATUS"] == "Approved") & (pa["AMT_CREDIT"] > 0)
            & (pa["AMT_ANNUITY"] > 0) & (pa["CNT_PAYMENT"] > 0)].copy()
    pa["ratio"] = pa["AMT_CREDIT"] / pa["AMT_ANNUITY"]
    pa["multiple"] = pa["CNT_PAYMENT"] * pa["AMT_ANNUITY"] / pa["AMT_CREDIT"]

    cash = pa[pa["NAME_CONTRACT_TYPE"] == "Cash loans"]
    edges = np.quantile(cash["ratio"], np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges[1:-1], cash["ratio"], side="right"), 0, n_bins - 1)
    bins = (cash.assign(bin=b).groupby("bin")
            .agg(loans=("multiple", "size"), ratio_from=("ratio", "min"), ratio_to=("ratio", "max"),
                 typical_term_months=("CNT_PAYMENT", "median"), mean_multiple=("multiple", "mean"))
            .reset_index())
    bins["gross_margin"] = bins["mean_multiple"] - 1
    g_rev = float(pa.loc[pa["NAME_CONTRACT_TYPE"] == "Consumer loans", "multiple"].mean() - 1)
    return bins, edges, g_rev


def loss_matrix(p, apps, bins, edges, g_rev, c_r):
    """Per-applicant margin and expected cost of each action. `apps`: test rows (same order as p)."""
    C = apps["AMT_CREDIT"].to_numpy(dtype=float)
    A = apps["AMT_ANNUITY"].to_numpy(dtype=float)
    cash = (apps["NAME_CONTRACT_TYPE"] == "Cash loans").to_numpy()
    ratio = C / A
    b = np.clip(np.searchsorted(edges[1:-1], ratio, side="right"), 0, len(bins) - 1)
    g = np.where(cash, bins["gross_margin"].to_numpy()[b], g_rev)
    missing = cash & ~np.isfinite(ratio)                     # no AMT_ANNUITY -> median cash-loan margin
    g[missing] = np.median(g[cash & np.isfinite(ratio)])
    m = g - C_FUND
    return pd.DataFrame({
        "SK_ID_CURR": apps["SK_ID_CURR"].to_numpy(), "loan_type": apps["NAME_CONTRACT_TYPE"].to_numpy(),
        "C": C, "ratio_P_A": ratio, "g": g, "m": m, "p": p,
        "cost_approve": p * LGD * C, "cost_decline": (1 - p) * m * C, "cost_review": np.full(len(p), c_r)})


# =============================================================================
# Part 3: optimization
# =============================================================================
def _lending(lm, action):
    C, p = lm["C"].to_numpy(), lm["p"].to_numpy()
    return float((C * ((action == 0) + (action == 2) * (1 - p))).sum())


def _solve(lm, k_cap, budget, duals=True):
    """Exact 0/1 solution (MILP) + shadow prices from the LP relaxation (duals=False skips the LP)."""
    n = len(lm)
    C, p = lm["C"].to_numpy(), lm["p"].to_numpy()
    cost = np.concatenate([lm["cost_approve"], lm["cost_decline"], lm["cost_review"]])   # [A..., D..., R...]
    eye = sparse.identity(n, format="csr")
    one_action = sparse.hstack([eye, eye, eye], format="csr")                            # x_A + x_D + x_R = 1
    review_row = np.concatenate([np.zeros(2 * n), np.ones(n)])
    budget_row = np.concatenate([C, np.zeros(n), C * (1 - p)])
    caps = sparse.csr_matrix(np.vstack([review_row, budget_row]))

    lam_review = lam_budget = None
    if duals:
        lp = linprog(cost, A_ub=caps, b_ub=[k_cap, budget], A_eq=one_action, b_eq=np.ones(n),
                     bounds=(0, 1), method="highs")
        if lp.status != 0:
            raise RuntimeError(f"LP failed: {lp.message}")
        lam_review, lam_budget = (-lp.ineqlin.marginals).tolist()    # >= 0: cost saved by one more unit

    res = milp(cost, integrality=np.ones(3 * n), bounds=Bounds(0, 1),
               constraints=[LinearConstraint(one_action, 1, 1),
                            LinearConstraint(caps, -np.inf, [k_cap, budget])],
               options={"disp": False, "mip_rel_gap": 1e-9})
    if res.status != 0:
        raise RuntimeError(f"MILP failed: {res.message}")
    x = np.round(res.x).reshape(3, n)
    action = x.argmax(axis=0)
    n_fractional = int((np.abs(lp.x - np.round(lp.x)) > 1e-6).reshape(3, n).any(axis=0).sum()) if duals else None
    return action, float(res.fun), lam_review, lam_budget, n_fractional


def _rule(lm, lam_review, lam_budget):
    """Decision rule with shadow prices: each applicant alone, cheapest 'priced' action."""
    C, p = lm["C"].to_numpy(), lm["p"].to_numpy()
    priced = np.c_[lm["cost_approve"] + lam_budget * C,
                   lm["cost_decline"],
                   lm["cost_review"] + lam_review + lam_budget * (1 - p) * C]
    return priced.argmin(axis=1)


def _summary(lm, action, label):
    p, C, m = lm["p"].to_numpy(), lm["C"].to_numpy(), lm["m"].to_numpy()
    cost = np.choose(action, [lm["cost_approve"], lm["cost_decline"], lm["cost_review"]])
    profit = np.where(action == 0, (1 - p) * m * C - p * LGD * C,
                      np.where(action == 2, (1 - p) * m * C - lm["cost_review"], 0.0))
    row = {"policy": label}
    for j, a in enumerate(ACTIONS):
        row[f"{a}_share"] = float(np.mean(action == j))
    row.update({"reviews": int((action == 2).sum()), "capital_lent": _lending(lm, action),
                "expected_loss_total": float(cost.sum()), "expected_loss_per_applicant": float(cost.mean()),
                "expected_profit_total": float(profit.sum()),
                "expected_default_rate_approved": float(p[action == 0].mean()) if (action == 0).any() else np.nan})
    return row


def _decision_map(lm, action, path):
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=110)
    for j, a in enumerate(ACTIONS):
        s = action == j
        ax.scatter(lm.loc[s, "p"], lm.loc[s, "C"], s=3, alpha=0.35, color=SERIES[j], linewidths=0,
                   label=f"{a} ({s.mean():.1%})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    leg_title = "Optimal decision, test batch"
    _style(ax, leg_title, "Calibrated probability of default (log scale)", "Loan amount AMT_CREDIT (log scale)")
    for h in ax.get_legend().legend_handles:
        h.set_sizes([30])
        h.set_alpha(1)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()


def optimize(k=K, b_share=B_SHARE, review_share=REVIEW_SHARE):
    cal = out_dir() / "test_calibrated.csv"
    if not cal.exists():
        raise FileNotFoundError("Run dc.calibrate() first (it writes test_calibrated.csv).")
    te = pd.read_csv(cal)
    apps = read_csv("application_test", usecols=["SK_ID_CURR", "NAME_CONTRACT_TYPE", "AMT_CREDIT", "AMT_ANNUITY"])
    apps = te[["SK_ID_CURR", "p_cal"]].merge(apps, on="SK_ID_CURR", how="left")

    # Part 2: loss matrix
    bins, edges, g_rev = margin_table()
    train_median = float(read_csv("application_train", usecols=["AMT_CREDIT"])["AMT_CREDIT"].median())
    c_r = review_share * train_median
    lm = loss_matrix(apps["p_cal"].to_numpy(), apps, bins, edges, g_rev, c_r)
    bins.to_csv(out_dir() / "margin_bins.csv", index=False)
    print("Loss matrix parameters")
    print(f"    LGD = {LGD},  funding cost = {C_FUND},  review cost c_R = {review_share:.0%} x median loan "
          f"{train_median:,.0f} = {c_r:,.0f}")
    print(f"    gross margin g: cash loans from {N_MARGIN_BINS} loan/instalment bins "
          f"({bins['gross_margin'].min():.2f} to {bins['gross_margin'].max():.2f}); revolving loans {g_rev:.3f}")
    print(f"    net margin m = g - {C_FUND}: median {np.median(lm['m']):.3f} "
          f"(10th-90th percentile {np.percentile(lm['m'], 10):.3f} to {np.percentile(lm['m'], 90):.3f})")

    # Part 3: unconstrained (course rule) -> constraints -> optimal solution
    n = len(lm)
    unc = lm[["cost_approve", "cost_decline", "cost_review"]].to_numpy().argmin(axis=1)
    k_cap = int(np.floor(k * n))
    budget = b_share * _lending(lm, unc)
    print(f"\nBatch: {n:,} test applicants.  Review capacity K = {k:.0%} -> {k_cap:,} reviews.  "
          f"Lending budget B = {b_share:.0%} of the unconstrained lending = {budget:,.0f}")
    action, obj, lam_r, lam_b, n_frac = _solve(lm, k_cap, budget)
    rule = _rule(lm, lam_r, lam_b)

    table = pd.DataFrame([_summary(lm, unc, "unconstrained (course rule)"),
                          _summary(lm, action, f"optimal: reviews <= {k:.0%}, lending <= B")]).set_index("policy").T
    print("\nResults")
    print(table.to_string(float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.0f}"))
    print(f"\n    review constraint: {int((action == 2).sum()):,} used of {k_cap:,};  "
          f"lending: {_lending(lm, action):,.0f} of {budget:,.0f}")

    # thresholds read off the solution
    print("\nShadow prices (from the LP relaxation)")
    print(f"    one more review slot is worth      {lam_r:,.0f}  (review cost c_R = {c_r:,.0f})")
    print(f"    one more unit of lending capital:  {lam_b:.4f}  per unit lent")
    print("Decision rule for each applicant alone (equivalent to the optimal batch solution):")
    print(f"    approve beats decline if  p < (m - {lam_b:.4f}) / (m + {LGD})")
    print(f"    review if  c_R + {lam_r:,.0f} + {lam_b:.4f} (1 - p) C  is below both other priced costs")
    print(f"    agreement of this rule with the solver's decisions: {np.mean(rule == action):.4%} "
          f"({n_frac} applicant(s) fractional in the LP relaxation)")
    med_m = float(np.median(lm["m"]))
    print(f"    e.g. median margin m = {med_m:.3f}: approval threshold p < {med_m / (med_m + LGD):.3f} without a budget, "
          f"p < {(med_m - lam_b) / (med_m + LGD):.3f} with it")

    # save
    out = lm.assign(action_unconstrained=np.array(ACTIONS)[unc], action_optimal=np.array(ACTIONS)[action])
    out.to_csv(out_dir() / "decisions_test.csv", index=False)
    table.to_csv(out_dir() / "policy_summary.csv")
    (out_dir() / "shadow_prices.json").write_text(json.dumps(
        {"lambda_review": lam_r, "lambda_budget": lam_b, "k_cap": k_cap, "budget": budget, "c_R": c_r,
         "objective": obj, "rule_agreement": float(np.mean(rule == action))}, indent=1))
    _decision_map(lm, action, out_dir() / "decision_map.png")
    print(f"Saved in {out_dir()}")
    return table
