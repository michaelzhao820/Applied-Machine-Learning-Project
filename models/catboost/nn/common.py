"""Definitions shared by the NN scripts (env hc) and the CatBoost analysis scripts (env cb). No torch here."""
from pathlib import Path

import numpy as np

NN_DIR = Path(__file__).resolve().parent
AGG_PREFIX = ("BURO_", "PREV_", "INS_", "POS_", "CC_", "BEH_", "CAT_", "RATE_PREV", "RATE_CUR")
AGG_EXACT = {"TOTAL_ANNUITY_INCOME", "HISTORY_RECORDS"}
TAB_GROUPS = ["EXT", "APP", "BUREAU_AGG", "PREV_AGG", "BEHAV_AGG"]
REL_GROUPS = ["REL_BUREAU", "REL_PREV"]


def is_app_feature(c):
    """Features computable from application_{train,test} alone (incl. current-loan RATE_PRED_*)."""
    return not c.startswith(AGG_PREFIX) and c not in AGG_EXACT


def feature_group(c):
    """Data-source groups for the group-Shapley analysis."""
    if c.startswith("EXT"):
        return "EXT"
    if c.startswith(("BURO_", "BEH_BURO", "CAT_BURO")):
        return "BUREAU_AGG"
    if c.startswith(("PREV_", "RATE_PREV", "RATE_CUR", "BEH_PREV", "CAT_PREV")):
        return "PREV_AGG"
    if c.startswith(("INS_", "POS_", "CC_", "BEH_")) or c in AGG_EXACT:
        return "BEHAV_AGG"
    return "APP"


def explain_set(folds, n=3000, n_bg=512, k=16):
    """Fixed rows to explain (fold-0 validation), background pool (fold-0 training rows) and, for every
    explained row, k background partners (interventional Shapley).  Cached so both envs use the same rows."""
    f = NN_DIR / "results" / "explain_set.npz"
    if f.exists():
        z = np.load(f)
        return z["rows"], z["bg"], z["pairs"]
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(np.where(folds == 0)[0], n, replace=False))
    bg = np.sort(rng.choice(np.where(folds != 0)[0], n_bg, replace=False))
    pairs = rng.choice(bg, (n, k))
    np.savez(f, rows=rows, bg=bg, pairs=pairs)
    return rows, bg, pairs


def shapley_from_values(v, G):
    """v: [2**G, N] coalition values (bit g set = group g from the explained row) -> [N, G] exact Shapley."""
    from math import factorial
    N = v.shape[1]
    phi = np.zeros((N, G))
    for S in range(2 ** G):
        s = bin(S).count("1")
        for g in range(G):
            if S >> g & 1:
                continue
            w = factorial(s) * factorial(G - s - 1) / factorial(G)
            phi[:, g] += w * (v[S | (1 << g)] - v[S])
    return phi
