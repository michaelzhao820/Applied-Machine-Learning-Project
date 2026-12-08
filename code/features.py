"""
Feature store: where all generated features live.

ONODERA saved every feature as its own small file (~140,000 files). On Windows that is very slow,
so here features are saved in GROUPS (one Parquet file per group/part, for train and test).
A group is one script + subset, e.g. 'f101_approved' (previous applications, approved only).
Any single feature can still be loaded by name.

    WORK_DIR/features/<group>__<part>_train.parquet   (rows in application_train order)
    WORK_DIR/features/<group>__<part>_test.parquet    (rows in application_test order)
    WORK_DIR/features/<group>.done                    (written when the whole group is finished)
"""
import gc
import re
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config
from common import load_table

KEY = "SK_ID_CURR"


def feature_dir():
    p = config.WORK_DIR / "features"
    p.mkdir(parents=True, exist_ok=True)
    return p


# =============================================================================
# Applicant order (train / test)
# =============================================================================
@lru_cache(maxsize=1)
def train_ids():
    return load_table("train", columns=[KEY])[KEY].to_numpy()


@lru_cache(maxsize=1)
def test_ids():
    return load_table("sub", columns=[KEY])[KEY].to_numpy()


def split_train_test(df_agg):
    """df_agg is indexed by SK_ID_CURR (one row per applicant).
    Returns (train, test) with rows in application order; applicants without data -> NaN
    (same as his pd.merge(train, df_agg, how='left'))."""
    return df_agg.reindex(train_ids()), df_agg.reindex(test_ids())


# =============================================================================
# Group bookkeeping
# =============================================================================
def group_done(group):
    return (feature_dir() / f"{group}.done").exists()


def start_group(group):
    """Remove leftovers of an unfinished earlier run of this group."""
    for f in feature_dir().glob(f"{group}__*"):
        f.unlink()
    m = feature_dir() / f"{group}.done"
    if m.exists():
        m.unlink()
    feature_index.cache_clear()


def finish_group(group):
    (feature_dir() / f"{group}.done").write_text("ok")
    feature_index.cache_clear()


def clean_name(c):
    """His to_feature(): '/' and ' ' become '-'."""
    return str(c).replace("/", "-").replace(" ", "-")


def _to_float32(df):
    out = {}
    for c in df.columns:
        v = df[c]
        if v.dtype == bool:
            v = v.astype(np.uint8)
        out[c] = v.to_numpy(dtype=np.float32, na_value=np.nan)
    return pd.DataFrame(out)


def save_part(group, part, train, test):
    """Save one part of a group. `train`/`test` have the same columns, rows in application order."""
    assert list(train.columns) == list(test.columns), "train/test columns differ"
    assert len(train) == len(train_ids()) and len(test) == len(test_ids())
    cols = [clean_name(c) for c in train.columns]
    if len(set(cols)) != len(cols):
        dup = pd.Index(cols)[pd.Index(cols).duplicated()].tolist()
        raise ValueError(f"duplicated feature names: {dup[:5]}")
    for df, which in [(train, "train"), (test, "test")]:
        x = _to_float32(df)
        x.columns = cols
        pq.write_table(pa.Table.from_pandas(x, preserve_index=False),
                       feature_dir() / f"{group}__{part}_{which}.parquet", compression="zstd")
        del x
    gc.collect()
    return len(cols)


# =============================================================================
# Reading features back
# =============================================================================
@lru_cache(maxsize=1)
def feature_index():
    """{feature name: (group, part file stem)} for every finished group."""
    idx = {}
    for f in sorted(feature_dir().glob("*_train.parquet")):
        stem = f.name[:-len("_train.parquet")]
        group = stem.split("__")[0]
        if not group_done(group):
            continue
        for c in pq.read_schema(f).names:
            idx[c] = (group, stem)
    return idx


def list_groups():
    return sorted(p.stem for p in feature_dir().glob("*.done"))


def group_features(group):
    return [c for c, (g, _) in feature_index().items() if g == group]


def load_features(names, which="train"):
    """Load features by name (from any groups) as one float32 DataFrame."""
    idx = feature_index()
    by_file = {}
    for n in names:
        by_file.setdefault(idx[n][1], []).append(n)
    parts = []
    for stem, cols in by_file.items():
        t = pq.read_table(feature_dir() / f"{stem}_{which}.parquet", columns=cols)
        parts.append(t.to_pandas(split_blocks=True, self_destruct=True))
        del t
    df = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    return df[list(names)]


def load_group(group, which="train"):
    return load_features(group_features(group), which)


def summarize_features():
    """Groups finished so far, with feature counts and disk size."""
    rows = []
    for g in list_groups():
        files = list(feature_dir().glob(f"{g}__*.parquet"))
        rows.append((g, len(group_features(g)), sum(f.stat().st_size for f in files) / 1024 ** 2))
    out = pd.DataFrame(rows, columns=["group", "features", "size_MB"])
    out["size_MB"] = out["size_MB"].round(0)
    return out


# =============================================================================
# His filters / encoders, re-implemented
# =============================================================================
def constant_columns(df, sample_size=None, seed=71):
    """His check_var(var_limit=0): columns whose variance is <= 0 (in a random sample of
    `sample_size` rows if given). All-missing columns are kept (their variance is NaN)."""
    d = df.sample(sample_size, random_state=seed) if (sample_size and len(df) > sample_size) else df
    var = d.var(numeric_only=False)
    return var[var <= 0].index.tolist()


def text_columns(df):
    return [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c].dtype)]


def get_dummies(df):
    """His utils.get_dummies: one-hot for text columns; binary ones keep only one dummy (drop_first)."""
    col = text_columns(df)
    nunique = df[col].nunique()
    col_binary = nunique[nunique == 2].index.tolist()
    col = [c for c in col if c not in col_binary]
    df = pd.get_dummies(df, columns=col, dtype=np.uint8)
    df = pd.get_dummies(df, columns=col_binary, drop_first=True, dtype=np.uint8)
    df.columns = [c.replace(" ", "-") for c in df.columns]
    return df


def label_encode(series_list, fill="na dayo"):
    """sklearn LabelEncoder fitted on all given series together (codes = sorted order)."""
    filled = [s.astype(object).where(s.notna(), fill).astype(str) for s in series_list]
    classes = np.unique(np.concatenate([f.to_numpy() for f in filled]))
    return [pd.Series(np.searchsorted(classes, f.to_numpy()), index=f.index) for f in filled]


def load_matrix(names, which="train", rows=None):
    """
    Load features straight into one float32 matrix (column-major), file by file.
    Much lighter on memory than load_features() for model training.
    rows=k loads only the first k applicants.
    """
    idx = feature_index()
    n = len(train_ids()) if which == "train" else len(test_ids())
    if rows is not None:
        n = min(n, rows)
    pos = {c: i for i, c in enumerate(names)}
    M = np.empty((n, len(names)), dtype=np.float32, order="F")
    by_file = {}
    for c in names:
        by_file.setdefault(idx[c][1], []).append(c)
    for stem, cols in by_file.items():
        t = pq.read_table(feature_dir() / f"{stem}_{which}.parquet", columns=cols)
        if rows is not None:
            t = t.slice(0, n)
        for c in cols:
            M[:, pos[c]] = t.column(c).to_numpy()
        del t
    gc.collect()
    return M
