"""HRSN - Hierarchical Relational Set Network for Home Credit (PyTorch, conda env `hc`).

Architecture (see NN_REPORT.md §2):
  1. Tabular branch  : every engineered feature -> quantile piecewise-linear encoding (PLE, T bins)
                       -> per-feature linear embedding; missing value -> learned per-feature "missing token";
                       categoricals -> embeddings.  Flatten -> MLP -> applicant vector t.
  2. Event level     : raw monthly / payment records (bureau_balance, installments, POS, credit card)
                       -> shared per-table MLP phi -> pooled *per parent loan* (mean + max + log count),
                       following the foreign-key tree (DeepSets on the nested sets).
  3. Loan level      : each bureau / previous-application record + its pooled events -> loan token;
                       + table-type & recency-rank embeddings; a [NONE] token is always present.
                       Self-attention across all loans of the applicant (cross-loan interactions).
  4. Applicant level : K cross-attention queries computed FROM t (applicant-conditioned pooling of the
                       history) -> r.  logit = MLP([t, r]).

Variants (--variant):
  tab        tabular branch only, all 638 features       (strong "MLP-PLE" NN baseline)
  tab_app    tabular branch only, application features only
  tab_nople  tab, but scalar quantile-normal inputs instead of PLE   (ablation)
  hrsn_app   application features + relational branch  (no hand-made aggregates: end-to-end)
  hrsn       all features + relational branch           (full model)
  hrsn_noq   hrsn with static (not applicant-conditioned) queries   (ablation)

Protocol: same `fold` column as CatBoost; 10% of the training folds is held out for early stopping
("inner" ES, unbiased).  We also log the validation AUC of every epoch so the optimistic
"best validation epoch" number (CatBoost's protocol) can be reported too.  EXT masking augmentation
(each EXT_SOURCE independently NaN w.p. 0.10 on training rows) as in the optimised CatBoost.

    python nn/hrsn.py --variant hrsn --seeds 42
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CB_DIR, WORK_DIR, ID_COL, N_FOLDS, SEED  # noqa: E402
from load_data import load_data  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import is_app_feature, feature_group  # noqa: E402,F401

NN_DIR = CB_DIR / "nn"
RES = NN_DIR / "results"
MOD = NN_DIR / "models"
for d in (RES, MOD):
    d.mkdir(parents=True, exist_ok=True)
EXTRA = WORK_DIR / "features_v2_extra.parquet"
REL = WORK_DIR / "nn" / "rel.npz"
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
EXT_DERIVED = ["EXT_MEAN", "EXT_STD", "EXT_MIN", "EXT_MAX", "EXT_PROD", "EXT_NAN_CNT", "EXT_WEIGHTED", "EXT2_CREDIT"]
DEV = torch.device("cuda")
# ============================================================================ data
def recompute_ext(X):  # identical to opt/exp.py (copied: exp.py imports catboost, not in this env)
    e = X[EXT]
    X["EXT_MEAN"], X["EXT_STD"], X["EXT_MIN"], X["EXT_MAX"] = e.mean(1), e.std(1), e.min(1), e.max(1)
    X["EXT_PROD"] = e.prod(1, min_count=3)
    X["EXT_NAN_CNT"] = e.isna().sum(1)
    X["EXT_WEIGHTED"] = e.iloc[:, 0].fillna(0) * 2 + e.iloc[:, 1].fillna(0) + e.iloc[:, 2].fillna(0) * 3
    X["EXT2_CREDIT"] = X["EXT_SOURCE_2"] * X["AMT_CREDIT"]
    return X


def mask_ext(X, frac, rng, mode="all"):
    X = X[EXT + ["AMT_CREDIT"]].copy()
    if mode == "all":
        X.loc[rng.random(len(X)) < frac, EXT] = np.nan
    else:
        for c in EXT:
            X.loc[rng.random(len(X)) < frac, c] = np.nan
    return recompute_ext(X)


class TabData:
    """Numeric matrix (float32, NaN kept) + integer-coded categoricals, train rows then test rows."""

    def __init__(self, T=16, cache=WORK_DIR / "nn" / "tab_cache.npz"):
        d = load_data()
        ex = pd.read_parquet(EXTRA).set_index(ID_COL)
        tr, te = ex.reindex(d["train_ids"]).reset_index(drop=True), ex.reindex(d["test_ids"]).reset_index(drop=True)
        cat_new = [c for c in ex.columns if c.startswith("CAT_")]
        for c in cat_new:
            tr[c], te[c] = tr[c].fillna("NA").astype(str), te[c].fillna("NA").astype(str)
        Xtr = pd.concat([d["X_train"], tr], axis=1)
        Xte = pd.concat([d["X_test"], te], axis=1)
        self.cat_cols = d["cat_features"] + cat_new
        self.num_cols = [c for c in Xtr.columns if c not in self.cat_cols]
        self.y, self.folds, self.train_ids, self.test_ids = d["y_train"], d["folds"], d["train_ids"], d["test_ids"]
        self.n_train = len(Xtr)
        self.frame_num = pd.concat([Xtr[self.num_cols], Xte[self.num_cols]], ignore_index=True).astype("float32")
        self.num = self.frame_num.values
        # categoricals: 0 unused, 1 = rare (<30 train rows) / unseen, 2.. categories (incl. the "NA" string)
        cats, self.cat_card, self.cat_na = [], [], []
        for c in self.cat_cols:
            vc = Xtr[c].value_counts()
            mp = {v: i + 2 for i, v in enumerate(vc[vc >= 30].index)}
            cats.append(pd.concat([Xtr[c], Xte[c]], ignore_index=True).map(mp).fillna(1).astype("int64").values)
            self.cat_card.append(len(mp) + 2)
            self.cat_na.append(mp.get("NA", 1))
        self.cat = np.stack(cats, 1)
        # PLE edges from training rows (unsupervised, no labels)
        self.T = T
        if cache.exists() and list(np.load(cache, allow_pickle=True)["cols"]) == self.num_cols:
            self.edges = np.load(cache)["edges"]
        else:
            edges = np.zeros((len(self.num_cols), T + 1), dtype="float32")
            qs = np.linspace(0, 1, T + 1)
            for j in range(len(self.num_cols)):
                x = self.num[: self.n_train, j]
                x = x[np.isfinite(x)]
                e = np.unique(np.quantile(x, qs)) if len(x) else np.array([0.0])
                if len(e) < 2:
                    e = np.array([e[0], e[0] + 1.0])
                pad = e[-1] + np.arange(1, T + 2 - len(e)) * (abs(e[-1]) + 1.0)
                edges[j] = np.concatenate([e, pad])[: T + 1]
            self.edges = edges
            np.savez(cache, edges=edges, cols=np.array(self.num_cols, dtype=object))
        # rank-gauss scalar for the no-PLE ablation
        self.qn_edges = self.edges

    def subset(self, cols_keep):
        idx_num = [i for i, c in enumerate(self.num_cols) if c in cols_keep]
        idx_cat = [i for i, c in enumerate(self.cat_cols) if c in cols_keep]
        return idx_num, idx_cat


class RelData:
    def __init__(self, ids_expected):
        z = np.load(REL)
        assert (z["ids"] == ids_expected).all(), "applicant order mismatch"
        self.meta = json.load(open(REL.with_name("rel_meta.json")))
        self.t = {}
        for k in z.files:
            if k == "ids":
                continue
            a = z[k]
            dt = torch.float16 if a.dtype == np.float16 else torch.int16
            self.t[k] = torch.from_numpy(a).to(DEV, dtype=dt)
        self.cap = self.meta["cap"]

    def batch(self, idx):
        """idx: LongTensor on DEV -> dict of float32 / long tensors."""
        out = {}
        for k, v in self.t.items():
            x = v[idx]
            out[k] = x.float() if k.endswith("_num") else x.long()
        return out


# ============================================================================ model
class PLEEmbed(nn.Module):
    """x [B,F] (NaN-filled), m [B,F] (1 = missing, may be fractional) -> [B,F,d]."""

    def __init__(self, edges, d, use_ple=True):
        super().__init__()
        e = torch.as_tensor(edges, dtype=torch.float32)
        self.register_buffer("lo", e[:, :-1])
        self.register_buffer("w", (e[:, 1:] - e[:, :-1]).clamp(min=1e-9))
        Fn, T = self.lo.shape
        self.use_ple = use_ple
        tin = T if use_ple else 1
        self.W = nn.Parameter(torch.randn(Fn, tin, d) / math.sqrt(tin))
        self.b = nn.Parameter(torch.zeros(Fn, d))
        self.miss = nn.Parameter(torch.randn(Fn, d) * 0.1)

    def encode(self, x):
        if self.use_ple:
            return ((x.unsqueeze(-1) - self.lo) / self.w).clamp(0, 1)  # [B,F,T]
        # quantile-normal scalar: fraction of bins below x, mapped through probit
        q = ((x.unsqueeze(-1) - self.lo) / self.w).clamp(0, 1).mean(-1).clamp(1e-3, 1 - 1e-3)
        return (math.sqrt(2) * torch.erfinv(2 * q - 1)).unsqueeze(-1)

    def forward(self, x, m):
        h = F.relu(torch.einsum("bft,ftd->bfd", self.encode(x), self.W) + self.b)
        m = m.unsqueeze(-1)
        return (1 - m) * h + m * self.miss


class CatEmbed(nn.Module):
    def __init__(self, cards, d):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, d) for c in cards])

    def forward(self, c):  # c [B, C] long -> [B, C, d]
        if not len(self.embs):
            return c.new_zeros(c.shape[0], 0, 1, dtype=torch.float32)
        return torch.stack([e(c[:, i]) for i, e in enumerate(self.embs)], 1)


def mlp(i, h, o, p=0.0):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, o))


def pool_by_parent(ev, par, mask, P):
    """ev [B,E,d], par [B,E] in [0,P], mask [B,E] -> [B,P+1, 2d+1] (mean, max, log1p count)."""
    B, E, d = ev.shape
    w = mask.unsqueeze(-1).to(ev.dtype)
    idx = par.clamp(0, P).unsqueeze(-1).expand(-1, -1, d)
    s = ev.new_zeros(B, P + 1, d).scatter_add_(1, idx, ev * w)
    cnt = ev.new_zeros(B, P + 1).scatter_add_(1, par.clamp(0, P), mask.to(ev.dtype))
    mean = s / cnt.clamp(min=1).unsqueeze(-1)
    evm = ev.masked_fill(~mask.unsqueeze(-1), -1e4)
    mx = ev.new_full((B, P + 1, d), -1e4).scatter_reduce(1, idx, evm, reduce="amax", include_self=True)
    mx = torch.where(cnt.unsqueeze(-1) > 0, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx, torch.log1p(cnt).unsqueeze(-1)], -1), cnt


class EventEnc(nn.Module):
    def __init__(self, n_num, cards, d, de=8):
        super().__init__()
        self.cat = CatEmbed(cards, de)
        self.phi = mlp(n_num + de * len(cards), 2 * d, d)

    def forward(self, num, cat=None):
        parts = [num]
        if cat is not None and len(self.cat.embs):
            parts.append(self.cat(cat.flatten(0, 1)).flatten(1).view(*num.shape[:2], -1))
        return F.gelu(self.phi(torch.cat(parts, -1)))


class RelationalBranch(nn.Module):
    def __init__(self, meta, d_t, d=64, n_q=4, heads=4, layers=2, conditioned=True, p=0.1, flat=False):
        super().__init__()
        self.flat = flat  # ablation: ignore the foreign-key nesting (all events of a table pooled together)
        tb, cap = meta["tables"], meta["cap"]
        self.cap = cap
        nnum = {k: len(v["num"]) for k, v in tb.items()}
        card = {k: list(v["cat"].values()) for k, v in tb.items()}
        self.ev = nn.ModuleDict({k: EventEnc(nnum[k], card[k], d) for k in ("bb", "ins", "pos", "cc")})
        pooled = 2 * d + 1
        self.bur_cat, self.prev_cat = CatEmbed(card["bur"], 8), CatEmbed(card["prev"], 8)
        self.bur_tok = mlp(nnum["bur"] + 8 * len(card["bur"]) + pooled + 1, 2 * d, d, p)
        self.prev_tok = mlp(nnum["prev"] + 8 * len(card["prev"]) + 3 * pooled + 1, 2 * d, d, p)
        self.type_emb = nn.Embedding(2, d)
        self.rank_b = nn.Embedding(cap["bur"] + 1, d)
        self.rank_p = nn.Embedding(cap["prev"] + 1, d)
        self.none_tok = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, p, batch_first=True, norm_first=True, activation="gelu")
        self.sa = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.n_q, self.d, self.conditioned = n_q, d, conditioned
        self.q = nn.Linear(d_t, n_q * d) if conditioned else None
        self.q_static = nn.Parameter(torch.randn(1, n_q, d) * 0.1)
        self.xa = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.out_dim = n_q * d

    def tokens(self, R):
        cap, B = self.cap, R["bur_len"].shape[0]
        dev = R["bur_len"].device
        ar = lambda n: torch.arange(n, device=dev)  # noqa: E731
        pools = {}
        for k, parent in (("bb", "bur"), ("ins", "prev"), ("pos", "prev"), ("cc", "prev")):
            m = ar(cap[k])[None] < R[f"{k}_len"][:, None]
            e = self.ev[k](R[f"{k}_num"], R.get(f"{k}_cat"))
            par = torch.full_like(R[f"{k}_par"], cap[parent]) if self.flat else R[f"{k}_par"]
            pools[k], cnt = pool_by_parent(e, par, m, cap[parent])
            pools[k + "_cnt"] = cnt
        # bureau tokens (+ orphan slot: events whose bureau record was truncated)
        Pb = cap["bur"]
        bnum = F.pad(R["bur_num"], (0, 0, 0, 1))
        bcat = self.bur_cat(F.pad(R["bur_cat"], (0, 0, 0, 1)).flatten(0, 1)).flatten(1).view(B, Pb + 1, -1)
        own_b = torch.cat([(ar(Pb)[None] < R["bur_len"][:, None]).float(), torch.zeros(B, 1, device=dev)], 1)
        tb = self.bur_tok(torch.cat([bnum, bcat, pools["bb"], own_b.unsqueeze(-1)], -1))
        tb = tb + self.type_emb.weight[0] + self.rank_b(ar(Pb + 1))[None]
        mb = (own_b > 0) | (pools["bb_cnt"] > 0)
        Pp = cap["prev"]
        pnum = F.pad(R["prev_num"], (0, 0, 0, 1))
        pcat = self.prev_cat(F.pad(R["prev_cat"], (0, 0, 0, 1)).flatten(0, 1)).flatten(1).view(B, Pp + 1, -1)
        own_p = torch.cat([(ar(Pp)[None] < R["prev_len"][:, None]).float(), torch.zeros(B, 1, device=dev)], 1)
        tp = self.prev_tok(torch.cat([pnum, pcat, pools["ins"], pools["pos"], pools["cc"], own_p.unsqueeze(-1)], -1))
        tp = tp + self.type_emb.weight[1] + self.rank_p(ar(Pp + 1))[None]
        mp = (own_p > 0) | (pools["ins_cnt"] > 0) | (pools["pos_cnt"] > 0) | (pools["cc_cnt"] > 0)
        tok = torch.cat([self.none_tok.expand(B, -1, -1), tb, tp], 1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=dev), mb, mp], 1)
        return tok, valid

    def forward(self, t, R, return_attn=False):
        tok, valid = self.tokens(R)
        h = self.sa(tok, src_key_padding_mask=~valid)
        B = t.shape[0]
        q = self.q(t).view(B, self.n_q, self.d) + self.q_static if self.conditioned else self.q_static.expand(B, -1, -1)
        o, a = self.xa(q, h, h, key_padding_mask=~valid, need_weights=return_attn, average_attn_weights=True)
        r = self.norm(o + q).flatten(1)
        return (r, a, valid) if return_attn else r


class HRSN(nn.Module):
    def __init__(self, edges, cat_cards, meta=None, d_emb=8, hidden=512, d_t=256, p=0.2, use_ple=True,
                 relational=True, conditioned=True, d_rel=64, flat=False):
        super().__init__()
        self.num = PLEEmbed(edges, d_emb, use_ple)
        self.cat = CatEmbed(cat_cards, d_emb)
        n_in = (edges.shape[0] + len(cat_cards)) * d_emb
        self.tab = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden, d_t), nn.GELU(), nn.Dropout(p))
        self.rel = RelationalBranch(meta, d_t, d=d_rel, conditioned=conditioned, flat=flat) if relational else None
        head_in = d_t + (self.rel.out_dim if relational else 0)
        self.head = nn.Sequential(nn.Linear(head_in, 128), nn.GELU(), nn.Dropout(p), nn.Linear(128, 1))

    def embed_tab(self, x, m, c):
        """per-feature embeddings [B, F_num + F_cat, d] - the input space used for gradient SHAP."""
        parts = [self.num(x, m)]
        if c.shape[1]:
            parts.append(self.cat(c))
        return torch.cat(parts, 1)

    def from_emb(self, E, R=None, return_attn=False):
        t = self.tab(E.flatten(1))
        if self.rel is None:
            return self.head(t).squeeze(-1)
        out = self.rel(t, R, return_attn)
        r = out[0] if return_attn else out
        logit = self.head(torch.cat([t, r], -1)).squeeze(-1)
        return (logit, out[1], out[2]) if return_attn else logit

    def forward(self, x, m, c, R=None):
        return self.from_emb(self.embed_tab(x, m, c), R)


# ============================================================================ training
VARIANTS = {
    "tab": dict(app_only=False, relational=False),
    "tab_app": dict(app_only=True, relational=False),
    "tab_nople": dict(app_only=False, relational=False, use_ple=False),
    "hrsn_app": dict(app_only=True, relational=True),
    "hrsn": dict(app_only=False, relational=True),
    "hrsn_noq": dict(app_only=False, relational=True, conditioned=False),
}


def build_inputs(tab, idx_num, idx_cat, num_override=None, rows=None):
    """rows: the rows `num_override` corresponds to (None = all rows)."""
    x = tab.num[:, idx_num] if num_override is None else num_override
    c = tab.cat[:, idx_cat] if rows is None else tab.cat[rows][:, idx_cat]
    m = np.isnan(x)
    return (torch.from_numpy(np.nan_to_num(x, nan=0.0)).to(DEV), torch.from_numpy(m.astype("float32")).to(DEV),
            torch.from_numpy(np.ascontiguousarray(c)).to(DEV))


@torch.no_grad()
def predict(model, X, M, C, rel, rows, bs=4096):
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        R = rel.batch(r) if rel is not None else None
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(X[r], M[r], C[r], R).float())
    return torch.sigmoid(torch.cat(out)).cpu().numpy()


def masked_copy(tab, idx_num, rows, frac, rng, mode):
    """numeric matrix (selected columns) of `rows`, with EXT masking applied (+ derived EXT recomputed)."""
    x = tab.num[rows][:, idx_num].copy()
    cols = [tab.num_cols[i] for i in idx_num]
    sub = mask_ext(tab.frame_num.iloc[rows].reset_index(drop=True), frac, rng, mode)
    for c in EXT + EXT_DERIVED:
        if c in cols:
            x[:, cols.index(c)] = sub[c].values.astype("float32")
    return x


HP = dict(demb=8, hidden=512, dropout=0.2, drel=64, fdrop=0.0, select=0, ema=0.0, frac=1.0, flat=0)


def run(variant, seeds, epochs=40, bs=512, lr=1e-3, wd=1e-5, patience=5, tag=None, save_models=True,
        aug=0.10, folds_to_run=None, hp=None):
    cfg = VARIANTS[variant]
    hp = {**HP, **(hp or {})}
    name = tag or variant
    log = open(NN_DIR / "logs" / f"{name}.log", "a")

    def P(s):
        s = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    tab = TabData()
    keep_all = [c for c in tab.num_cols + tab.cat_cols if (is_app_feature(c) or not cfg["app_only"])]
    imps = json.load(open(CB_DIR / "opt" / "results" / "final_v2_aug.json"))["importance"] if hp["select"] else None

    def fold_inputs(k):
        keep = keep_all
        if hp["select"]:
            imp = pd.Series(imps[k]).reindex(keep_all).fillna(0).sort_values(ascending=False)
            keep = list(imp.index[: hp["select"]])
        idx_num, idx_cat = tab.subset(set(keep))
        return idx_num, idx_cat, tab.edges[idx_num], [tab.cat_card[i] for i in idx_cat]

    rel = RelData(np.concatenate([tab.train_ids, tab.test_ids])) if cfg["relational"] else None
    y, folds, n_tr = tab.y, tab.folds, tab.n_train
    test_rows = torch.arange(n_tr, n_tr + len(tab.test_ids), device=DEV)
    P(f"=== {name}: {cfg} | hp {hp} lr {lr} wd {wd} bs {bs} | features {len(keep_all)} | seeds {seeds}")
    oof = np.zeros(n_tr)
    rob = {"ext_missing_1.0": np.zeros(n_tr), "ext_missing_0.5": np.zeros(n_tr)}
    test = np.zeros(len(tab.test_ids))
    hist, fold_auc, fold_auc_valbest, times, best_ep = [], [], [], [], []
    for k in (folds_to_run or range(N_FOLDS)):
        t0 = time.time()
        idx_num, idx_cat, edges, cards = fold_inputs(k)
        X, M, C = build_inputs(tab, idx_num, idx_cat)
        tr_all, va = np.where(folds != k)[0], np.where(folds == k)[0]
        tr, es = train_test_split(tr_all, test_size=0.1, stratify=y[tr_all], random_state=SEED)
        if hp["frac"] < 1:  # learning-curve experiments: stratified subsample of the training rows
            tr, _ = train_test_split(tr, train_size=hp["frac"], stratify=y[tr], random_state=SEED)
        # training inputs: EXT-masked copy (fixed once per fold, like the CatBoost run)
        rng = np.random.default_rng(SEED + k)
        Xtr_np = masked_copy(tab, idx_num, tr, aug, rng, "each") if aug else tab.num[tr][:, idx_num]
        Xtr, Mtr, Ctr = build_inputs(tab, idx_num, idx_cat, Xtr_np, rows=tr)
        tr_t = torch.as_tensor(tr, device=DEV)
        ytr = torch.as_tensor(y[tr], device=DEV, dtype=torch.float32)
        es_t, va_t = torch.as_tensor(es, device=DEV), torch.as_tensor(va, device=DEV)
        rob_inputs = {}
        for lvl in (1.0, 0.5):
            xr = masked_copy(tab, idx_num, va, lvl, np.random.default_rng(100 + k), "all")
            rob_inputs[lvl] = build_inputs(tab, idx_num, idx_cat, xr, rows=va)
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            model = HRSN(edges, cards, rel.meta if rel else None, use_ple=cfg.get("use_ple", True),
                         relational=cfg["relational"], conditioned=cfg.get("conditioned", True),
                         d_emb=hp["demb"], hidden=hp["hidden"], p=hp["dropout"], d_rel=hp["drel"],
                         flat=bool(hp["flat"])).to(DEV)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            scaler = torch.amp.GradScaler()
            best, best_state, bad, cur_lr, h = -1, None, 0, lr, []
            ema = copy.deepcopy(model) if hp["ema"] > 0 else None  # EMA of weights, used for evaluation
            ev = ema if ema is not None else model
            for ep in range(epochs):
                model.train()
                perm = torch.randperm(len(tr), device=DEV)
                tl, nb = 0.0, 0
                te0 = time.time()
                for i in range(0, len(perm), bs):
                    b = perm[i:i + bs]
                    R = rel.batch(tr_t[b]) if rel else None
                    mb = Mtr[b]
                    if hp["fdrop"] > 0:  # missing-token dropout: hide random features behind their missing token
                        mb = torch.maximum(mb, (torch.rand_like(mb) < hp["fdrop"]).float())
                    with torch.autocast("cuda", dtype=torch.float16):
                        logit = model(Xtr[b], mb, Ctr[b], R)
                        loss = F.binary_cross_entropy_with_logits(logit.float(), ytr[b])
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    if ema is not None:
                        with torch.no_grad():
                            for pe, pm in zip(ema.parameters(), model.parameters()):
                                pe.lerp_(pm, 1 - hp["ema"])
                    tl += loss.item()
                    nb += 1
                p_es = predict(ev, X, M, C, rel, es_t)
                p_va = predict(ev, X, M, C, rel, va_t)
                a_es, a_va = roc_auc_score(y[es], p_es), roc_auc_score(y[va], p_va)
                h.append(dict(ep=ep, loss=tl / nb, es_auc=a_es, val_auc=a_va, lr=cur_lr, sec=time.time() - te0))
                P(f"  {name} f{k} s{s} ep{ep:02d} loss {tl / nb:.4f} inner {a_es:.5f} val {a_va:.5f} lr {cur_lr:.1e} {time.time() - te0:.0f}s")
                if a_es > best + 1e-5:
                    best, bad = a_es, 0
                    best_state = {kk: v.detach().clone() for kk, v in ev.state_dict().items()}
                    best_va_pred = p_va
                else:
                    bad += 1
                    if bad % 2 == 0:  # plateau -> halve lr
                        cur_lr /= 2
                        for g in opt.param_groups:
                            g["lr"] = cur_lr
                    if bad >= patience:
                        break
            model.load_state_dict(best_state)
            if save_models:
                torch.save(dict(state=best_state, idx_num=idx_num, idx_cat=idx_cat, variant=variant, cfg=cfg, hp=hp),
                           MOD / f"{name}_f{k}_s{s}.pt")
            oof[va] += best_va_pred / len(seeds)
            vbest = max(h, key=lambda r: r["val_auc"])
            for lvl, (xr, mr, cr) in rob_inputs.items():
                if rel is None:
                    pr = predict(model, xr, mr, cr, None, torch.arange(len(va), device=DEV))
                else:
                    pr = predict_rel_sub(model, xr, mr, cr, rel, va_t)
                rob[f"ext_missing_{lvl}"][va] += pr / len(seeds)
            test += predict(model, X, M, C, rel, test_rows) / (N_FOLDS * len(seeds))
            best_ep.append(int(np.argmax([r["es_auc"] for r in h])))
            hist.append(dict(fold=k, seed=s, history=h, best_val_epoch_auc=vbest["val_auc"]))
            del model, opt, ema, ev
            torch.cuda.empty_cache()
        fold_auc.append(roc_auc_score(y[va], oof[va]))
        fold_auc_valbest.append(float(np.mean([hh["best_val_epoch_auc"] for hh in hist if hh["fold"] == k])))
        times.append(time.time() - t0)
        P(f"  {name} fold {k}: AUC {fold_auc[-1]:.5f} (best-val-epoch {fold_auc_valbest[-1]:.5f}) "
          f"EXT-NaN AUC {roc_auc_score(y[va], rob['ext_missing_1.0'][va]):.5f} {times[-1] / 60:.1f} min")
    done = np.concatenate([np.where(folds == k)[0] for k in (folds_to_run or range(N_FOLDS))])
    res = dict(name=name, variant=variant, cfg=cfg, seeds=list(seeds), fold_auc=fold_auc,
               mean_auc=float(np.mean(fold_auc)), std_auc=float(np.std(fold_auc)),
               oof_auc=float(roc_auc_score(y[done], oof[done])),
               fold_auc_best_val_epoch=fold_auc_valbest, mean_auc_best_val_epoch=float(np.mean(fold_auc_valbest)),
               mean_pred=float(oof[done].mean()), best_epoch=best_ep, total_time_s=float(sum(times)),
               n_num=len(idx_num), n_cat=len(idx_cat), hp=dict(epochs=epochs, bs=bs, lr=lr, wd=wd, patience=patience, aug=aug, **hp),
               robustness={kk: dict(auc=float(roc_auc_score(y[done], v[done])), mean_pred=float(v[done].mean()))
                           for kk, v in rob.items()},
               history=hist)
    P(f"=== {name}: mean {res['mean_auc']:.5f} ± {res['std_auc']:.5f} OOF {res['oof_auc']:.5f} "
      f"(best-val-epoch {res['mean_auc_best_val_epoch']:.5f}) EXT-NaN {res['robustness']['ext_missing_1.0']['auc']:.5f} "
      f"meanpred {res['robustness']['ext_missing_1.0']['mean_pred']:.4f} | {res['total_time_s'] / 60:.1f} min")
    json.dump(res, open(RES / f"{name}.json", "w"), indent=1)
    np.save(RES / f"{name}_oof.npy", oof.astype("float32"))
    np.save(RES / f"{name}_test.npy", test)
    return res


@torch.no_grad()
def predict_rel_sub(model, xr, mr, cr, rel, rows_global, bs=4096):
    """predict for a perturbed copy (xr rows aligned with rows_global) that still needs relational data."""
    model.eval()
    out = []
    for i in range(0, len(rows_global), bs):
        g = rows_global[i:i + bs]
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(xr[i:i + bs], mr[i:i + bs], cr[i:i + bs], rel.batch(g)).float())
    return torch.sigmoid(torch.cat(out)).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    ap.add_argument("--tag")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--aug", type=float, default=0.10)
    ap.add_argument("--folds", type=int, nargs="*")
    for k, v in HP.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    run(a.variant, a.seeds, a.epochs, a.bs, a.lr, a.wd, tag=a.tag, aug=a.aug, folds_to_run=a.folds,
        hp={k: getattr(a, k) for k in HP})


if __name__ == "__main__":
    main()
