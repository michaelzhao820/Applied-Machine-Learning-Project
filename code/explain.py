"""
Step 2.2: explain every DECLINED or REVIEWED test applicant (after dc.calibrate() and dc.optimize()).

    import explain as ex
    ex.explain()

1. Decisions in four settings (whole test batch):
     unconstrained (loss matrix only) and full constrained   <- saved by dc.optimize()
     A = review cap only,  B = budget only (same B)            <- solved here, used for review -> decline
2. SHAP (TreeSHAP, LightGBM pred_contrib) of the 5 Round-3 fold models, averaged, in log-odds,
   for the declined and reviewed applicants.
3. Features grouped into plain-language reason categories; gender and family status are never given
   as reasons (reported separately as a flag).
4. Risk reasons: top 4 categories that RAISED the risk (sum of SHAP >= 0.05 in log-odds).
5. Case of each applicant (what drove the decision) and the message shown to the applicant:

   unconstrained -> constrained   logic                                   cases
   decline -> decline             typical-loan test (median C and m)      R1 risk / R2 the loan
   review  -> review              typical-loan test                       V1 risk / V2 the loan
   approve -> decline             always the budget                       R4
   approve -> review              always the budget                       V3
   review  -> decline             solves A and B                          RD1 capacity / RD2 budget /
                                                                          RD3 either / RD4 both together
   review  -> approve             approved, nothing to explain

Outputs: WORK_DIR/decision/reason_codes_test.csv, reason_summary.csv, category_importance.csv,
         top_reasons_declined.png
"""
import json

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import decision as dc
from final_model import load_top_n

N = 600
N_REASONS = 4
MIN_CONTRIB = 0.05            # log-odds; smaller pushes are not listed as reasons
CHUNK = 5000                  # applicants per SHAP batch (memory)
PROTECTED = ("CODE_GENDER", "NAME_FAMILY_STATUS")
PROTECTED_CAT = "Protected attribute"

REASON_TEXT = {
    "External credit scores": "Your scores from external credit bureaus",
    "Application details": "Information in your application (such as income, employment and loan size relative to income)",
    "Previous Home Credit applications": "Your history of previous applications with us",
    "POS / cash loan history": "Your history on previous point-of-sale and cash loans with us",
    "Instalment repayment history": "Your repayment history on previous instalment loans",
    "Credit card history": "Your credit card history with us",
    "Credit bureau records": "Your credit bureau records (loans with other lenders)",
}
CASES = {
    "R1": "decline - risk",
    "R2": "decline - the requested loan",
    "R4": "decline - lending budget (approved without constraints)",
    "RD1": "decline - review capacity (reviewed without constraints)",
    "RD2": "decline - lending budget (reviewed without constraints)",
    "RD3": "decline - either review capacity or budget (reviewed without constraints)",
    "RD4": "decline - review capacity and budget together (reviewed without constraints)",
    "V1": "review - risk",
    "V2": "review - the requested loan",
    "V3": "review - lending budget (approved without constraints)",
}
A_, D_, R_ = 0, 1, 2


def category(feature):
    if any(s in feature for s in PROTECTED):
        return PROTECTED_CAT
    if "EXT_SOURCE" in feature:
        return "External credit scores"
    head = feature[:2]
    if head == "f0":
        return "Application details"
    if head == "f1" or feature.startswith("f70"):
        return "Previous Home Credit applications"
    return {"f2": "POS / cash loan history", "f3": "Instalment repayment history",
            "f4": "Credit card history", "f5": "Credit bureau records",
            "f6": "Credit bureau records"}.get(head, "Other")


# =============================================================================
# decisions
# =============================================================================
def _unconstrained(p, C, m, c_r):
    return np.argmin(np.c_[p * dc.LGD * C, (1 - p) * m * C, np.full(len(p), c_r)], axis=1)


def _loan_part(p, C, m, c_r, C_med, m_med):
    """Typical-loan test: does the decision change with a typical loan? If so, which part (amount / terms)?"""
    own = _unconstrained(p, C, m, c_r)
    both = _unconstrained(p, np.full_like(C, C_med), np.full_like(m, m_med), c_r) != own
    amount = _unconstrained(p, np.full_like(C, C_med), m, c_r) != own
    terms = _unconstrained(p, C, np.full_like(m, m_med), c_r) != own
    part = np.where(amount & ~terms, "amount", np.where(terms & ~amount, "terms", "amount and terms"))
    return both, np.where(both, part, "")


def _cases(d, act_a, act_b, C_med, m_med, c_r):
    unc, opt = d["unc"].to_numpy(), d["opt"].to_numpy()
    p, C, m = d["p"].to_numpy(), d["C"].to_numpy(), d["m"].to_numpy()
    loan_driven, part = _loan_part(p, C, m, c_r, C_med, m_med)
    case = np.full(len(d), "", dtype=object)
    case[(unc == D_) & (opt == D_)] = np.where(loan_driven, "R2", "R1")[(unc == D_) & (opt == D_)]
    case[(unc == R_) & (opt == R_)] = np.where(loan_driven, "V2", "V1")[(unc == R_) & (opt == R_)]
    case[(unc == A_) & (opt == D_)] = "R4"
    case[(unc == A_) & (opt == R_)] = "V3"
    rd = (unc == R_) & (opt == D_)
    a_dec, b_dec = act_a == D_, act_b == D_
    case[rd & a_dec & ~b_dec] = "RD1"
    case[rd & ~a_dec & b_dec] = "RD2"
    case[rd & a_dec & b_dec] = "RD3"
    case[rd & ~a_dec & ~b_dec] = "RD4"
    part = np.where(np.isin(case, ["R2", "V2"]), part, "")
    return case, part


# =============================================================================
# SHAP
# =============================================================================
def shap_values(ids, n=N):
    """Average TreeSHAP contributions (log-odds) of the 5 Round-3 fold models. Returns (features, values, base, X)."""
    feats = pd.read_csv(config.WORK_DIR / "final" / f"features_top{n}.csv")["feature"].tolist()
    test = load_top_n(n, "test").set_index("SK_ID_CURR").loc[ids]
    X = test[feats].to_numpy(dtype=np.float32)
    del test
    files = sorted((config.WORK_DIR / "selection" / "round3" / f"top{n}").glob("model_fold*.txt"))
    contrib = np.zeros((len(X), len(feats) + 1))
    for k, f in enumerate(files, 1):
        booster = lgb.Booster(model_file=str(f))
        with dc_timer(f"    SHAP, fold model {k} of {len(files)} ({len(X):,} applicants)"):
            for s in range(0, len(X), CHUNK):
                contrib[s:s + CHUNK] += booster.predict(X[s:s + CHUNK], pred_contrib=True) / len(files)
    return feats, contrib[:, :-1], contrib[:, -1], X


def dc_timer(label):
    from common import timer
    return timer(label)


def _top_reasons(cat_sums, cats, shap, X, feats):
    """Top-N_REASONS categories with a positive total >= MIN_CONTRIB (protected excluded) + their main feature."""
    feat_cat = np.array([category(f) for f in feats])
    rows = []
    for i in range(len(cat_sums)):
        s = cat_sums.iloc[i].drop(PROTECTED_CAT, errors="ignore")
        s = s[s >= MIN_CONTRIB].sort_values(ascending=False).head(N_REASONS)
        row = {}
        for k, (c, v) in enumerate(s.items(), 1):
            j = np.where(feat_cat == c)[0]
            top = j[np.argmax(shap[i, j])]
            row.update({f"reason_{k}": c, f"contribution_{k}": round(float(v), 4),
                        f"main_feature_{k}": feats[top], f"main_feature_value_{k}": X[i, top]})
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# messages
# =============================================================================
def _reason_lines(reasons):
    if not reasons:
        return "No single factor stood out; the decision reflects your overall profile."
    return "\n".join(f"{k}. {REASON_TEXT.get(r, r)}" for k, r in enumerate(reasons, 1))


def message(case, part, reasons):
    L = _reason_lines(reasons)
    start = "Thank you for your application. "
    near = ("Your application was close to our approval limit and would normally be checked by a credit "
            "officer. ")
    if case == "R1":
        return (start + "We are unable to approve it at this time. The main factors in this decision were:\n"
                + L + "\nYou may reapply in the future if your circumstances change.")
    if case == "R2":
        what = {"amount": ("For a loan of the requested amount, we could not justify approval or a further "
                           "check at your current risk level.", "A different loan amount may be possible."),
                "terms": ("The requested loan's terms do not justify approval at your current risk level.",
                          "A different loan product may be possible."),
                "amount and terms": ("Given the requested loan's amount and terms, we could not justify "
                                     "approval at your current risk level.",
                                     "A different loan amount or product may be possible.")}[part]
        return start + what[0] + " The main risk factors were:\n" + L + "\n" + what[1]
    if case == "R4":
        return (start + "Under our current lending limits, we are unable to approve the requested loan at "
                "your current risk level. The main risk factors were:\n" + L +
                "\nYou may reapply later, or apply for a smaller amount or a different loan product.")
    if case == "RD1":
        return (start + near + "However, our review capacity for this period is full. Based on our automatic "
                "assessment, we are unable to approve it at this time. The main factors were:\n" + L +
                "\nYou may reapply in a later period, when review capacity may be available.")
    if case == "RD2":
        return (start + near + "However, under our current lending limits, the requested loan does not qualify "
                "at your current risk level. The main risk factors were:\n" + L +
                "\nYou may reapply later, or apply for a smaller amount or a different loan product.")
    if case == "RD3":
        return (start + near + "However, our review capacity for this period is full, and under our current "
                "lending limits the requested loan does not qualify at your current risk level. The main risk "
                "factors were:\n" + L +
                "\nYou may reapply in a later period, or apply for a smaller amount or a different loan product.")
    if case == "RD4":
        return (start + near + "With both our review capacity and our lending limits fully used this period, "
                "we are unable to approve the requested loan at your current risk level. The main risk factors "
                "were:\n" + L +
                "\nYou may reapply in a later period, or apply for a smaller amount or a different loan product.")
    if case == "V1":
        return (start + "Your application needs a closer look before we decide, mainly because of:\n" + L +
                "\nA credit officer will review it.")
    if case == "V2":
        what = {"amount": ("Because of the amount requested", "A smaller amount could be decided immediately."),
                "terms": ("Because of the terms of the requested loan",
                          "A different loan product could be decided immediately."),
                "amount and terms": ("Because of the amount and terms of the requested loan",
                                     "A different loan amount or product could be decided immediately.")}[part]
        return (start + what[0] + ", a credit officer will check your application before we decide. "
                "The main risk factors were:\n" + L + "\n" + what[1])
    if case == "V3":
        return (start + "To make sure we lend responsibly within our current limits, a credit officer will "
                "check your application. The main factors are:\n" + L)
    return ""


# =============================================================================
# main
# =============================================================================
def explain(n=N, n_examples=1):
    out = dc.out_dir()
    d = pd.read_csv(out / "decisions_test.csv")
    info = json.loads((out / "shadow_prices.json").read_text())
    idx = {a: j for j, a in enumerate(dc.ACTIONS)}
    d["unc"] = d["action_unconstrained"].map(idx)
    d["opt"] = d["action_optimal"].map(idx)
    c_r, k_cap, budget = info["c_R"], info["k_cap"], info["budget"]
    nb = len(d)

    # 1. single-constraint solves (whole batch), needed only for review -> decline
    act_a = act_b = np.full(nb, -1)
    if ((d["unc"] == R_) & (d["opt"] == D_)).any():
        lm = d[["C", "p", "cost_approve", "cost_decline", "cost_review"]]
        with dc_timer("solve A: review cap only (whole batch)"):
            act_a = dc._solve(lm, k_cap, float(d["C"].sum()) * 2, duals=False)[0]
        with dc_timer("solve B: budget only (whole batch)"):
            act_b = dc._solve(lm, nb, budget, duals=False)[0]
    d["action_cap_only"] = np.where(act_a >= 0, np.array(dc.ACTIONS)[np.clip(act_a, 0, 2)], "not solved")
    d["action_budget_only"] = np.where(act_b >= 0, np.array(dc.ACTIONS)[np.clip(act_b, 0, 2)], "not solved")

    # 2. cases (declined + reviewed under the constrained solution)
    C_med, m_med = float(d["C"].median()), float(d["m"].median())
    d["case"], d["loan_part"] = _cases(d, act_a, act_b, C_med, m_med, c_r)
    ex = d[d["opt"].isin([D_, R_])].reset_index(drop=True)
    print(f"\nExplaining {len(ex):,} of {nb:,} test applicants "
          f"({(ex['opt'] == D_).sum():,} declined, {(ex['opt'] == R_).sum():,} reviewed). "
          f"Typical loan: C = {C_med:,.0f}, m = {m_med:.3f}")

    # 3. SHAP -> categories
    feats, shap, base, X = shap_values(ex["SK_ID_CURR"].to_numpy(), n)
    cats = pd.Series([category(f) for f in feats])
    cat_sums = pd.DataFrame(shap, columns=feats).T.groupby(cats.to_numpy()).sum().T
    p_raw = pd.read_csv(out / "test_calibrated.csv").set_index("SK_ID_CURR").loc[ex["SK_ID_CURR"], "p_raw"].to_numpy()
    p_shap = 1 / (1 + np.exp(-(base + shap.sum(axis=1))))
    print(f"    check: SHAP total vs model probability, median |difference| = {np.median(np.abs(p_shap - p_raw)):.5f}")

    # 4. reasons, protected flag, messages
    reasons = _top_reasons(cat_sums, cats, shap, X, feats)
    with_prot = cat_sums.apply(lambda r: r[r >= MIN_CONTRIB].sort_values(ascending=False).head(N_REASONS).index, axis=1)
    prot_flag = with_prot.apply(lambda ix: PROTECTED_CAT in ix).to_numpy()
    rcols = [f"reason_{k}" for k in range(1, N_REASONS + 1) if f"reason_{k}" in reasons]
    reason_lists = [[r for r in row if isinstance(r, str)] for row in reasons[rcols].itertuples(index=False)]
    ex["case_description"] = ex["case"].map(CASES)
    ex["protected_in_top4"] = prot_flag
    ex["message"] = [message(c, pt, rl) for c, pt, rl in zip(ex["case"], ex["loan_part"], reason_lists)]
    keep = ["SK_ID_CURR", "loan_type", "C", "m", "p", "action_unconstrained", "action_cap_only",
            "action_budget_only", "action_optimal", "case", "case_description", "loan_part"]
    result = pd.concat([ex[keep], reasons, ex[["protected_in_top4", "message"]]], axis=1)
    result.to_csv(out / "reason_codes_test.csv", index=False)

    # 5. summaries
    summary = (result.groupby(["case", "case_description"]).size().rename("applicants").reset_index()
               .assign(share_of_explained=lambda t: (t["applicants"] / len(result)).round(4)))
    summary.to_csv(out / "reason_summary.csv", index=False)
    print("\nWhat drove each decision")
    print(summary.to_string(index=False))

    importance = cat_sums.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_frame()
    importance["share_as_top_reason_declined"] = (
        result.loc[result["action_optimal"] == "decline", "reason_1"].value_counts(normalize=True)
        .reindex(importance.index).fillna(0).round(4))
    importance.to_csv(out / "category_importance.csv")
    print("\nReason categories: mean |SHAP| (log-odds) over the explained applicants, and share as #1 reason "
          "among declined applicants")
    print(importance.round(4).to_string())
    print(f"\nProtected attributes (gender, family status) would have been among the top {N_REASONS} reasons for "
          f"{prot_flag.mean():.1%} of explained applicants. They are never given as reasons; note that the model "
          "uses them.")

    _plot_top_reasons(result, out / "top_reasons_declined.png")

    print("\nExamples")
    for c in CASES:
        rows = result[result["case"] == c].head(n_examples)
        for _, r in rows.iterrows():
            trail = (f"unconstrained {r['action_unconstrained']}  ->  constrained {r['action_optimal']}"
                     + (f"   (review cap only: {r['action_cap_only']}, budget only: {r['action_budget_only']})"
                        if c.startswith("RD") else ""))
            print(f"\n[{c}] {CASES[c]}   applicant {r['SK_ID_CURR']}, loan {r['C']:,.0f}, m = {r['m']:.2f}, "
                  f"p = {r['p']:.3f}\n    {trail}")
            for k in range(1, N_REASONS + 1):
                if isinstance(r.get(f"reason_{k}"), str):
                    print(f"    reason {k}: {r[f'reason_{k}']:<36s} +{r[f'contribution_{k}']:.3f}   "
                          f"({r[f'main_feature_{k}']} = {r[f'main_feature_value_{k}']:.4g})")
            print("    message: " + r["message"].replace("\n", "\n             "))
    print(f"\nSaved in {out}")
    return result


def _plot_top_reasons(result, path):
    dec = result[result["action_optimal"] == "decline"]
    counts = pd.concat([dec[f"reason_{k}"] for k in range(1, N_REASONS + 1) if f"reason_{k}" in dec]) \
        .value_counts().sort_values()
    if counts.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(counts) + 1.2), dpi=110)
    ax.barh(counts.index, counts.to_numpy() / len(dec), color=dc.SERIES[0], height=0.6)
    for y, v in enumerate(counts.to_numpy() / len(dec)):
        ax.text(v + 0.005, y, f"{v:.0%}", va="center", color=dc.INK, fontsize=9)
    ax.set_title(f"Reasons given to declined applicants ({len(dec):,})", color=dc.INK, loc="left", fontsize=12)
    ax.set_xlabel(f"Share of declined applicants with this among their top {N_REASONS} reasons", color=dc.INK)
    ax.grid(axis="x", color=dc.GRID, linewidth=0.8)
    ax.tick_params(colors=dc.MUTED)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.show()
