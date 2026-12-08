"""
Shared helpers: reading/writing tables, memory-saving, logging.
"""
import gc
import time
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import config


# =============================================================================
# Folders
# =============================================================================
def data_dir():
    """Intermediate tables produced by Stage A."""
    p = config.WORK_DIR / "data"
    p.mkdir(parents=True, exist_ok=True)
    return p


def table_path(name):
    return data_dir() / f"{name}.parquet"


def table_exists(name):
    return table_path(name).exists()


# =============================================================================
# Reading raw CSVs and saved tables
# =============================================================================
def read_csv(name, **kwargs):
    """Read one of the original Kaggle CSVs, e.g. read_csv('bureau')."""
    return pd.read_csv(config.DATA_DIR / f"{name}.csv", **kwargs)


def save_table(df, name):
    """
    Save a table as Parquet, in chunks, so that big tables do not need
    a second full copy in memory while being written.
    """
    path = table_path(name)
    tmp = path.with_suffix(".parquet.tmp")
    n = len(df)
    step = config.CHUNK_ROWS
    writer = None
    schema = None
    try:
        for start in range(0, max(n, 1), step):
            part = df.iloc[start:start + step]
            table = pa.Table.from_pandas(part, schema=schema, preserve_index=False)
            if writer is None:
                schema = table.schema
                writer = pq.ParquetWriter(tmp, schema, compression="zstd")
            writer.write_table(table)
            del part, table
    finally:
        if writer is not None:
            writer.close()
    tmp.replace(path)          # only appears under its final name when complete


def load_table(name, columns=None):
    """Load a table saved by save_table (optionally only some columns)."""
    table = pq.read_table(table_path(name), columns=columns)
    # self_destruct frees each Arrow column as soon as it is converted -> ~1x memory instead of 2x
    df = table.to_pandas(split_blocks=True, self_destruct=True)
    del table
    gc.collect()
    return df


def table_columns(name):
    return pq.read_schema(table_path(name)).names


# =============================================================================
# Memory helpers
# =============================================================================
ID_COLS = {"SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU"}


def downcast(df, exclude=()):
    """float64 -> float32 for every float column (IDs and `exclude` untouched)."""
    skip = ID_COLS | set(exclude)
    for c in df.columns:
        if c not in skip and df[c].dtype == np.float64:
            df[c] = df[c].astype(np.float32)
    return df


def replace_inf(df):
    """+/-inf -> NaN in every numeric column (ONODERA does this at the end of each table)."""
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c].dtype):
            v = df[c].to_numpy()
            if np.isinf(v).any():
                df[c] = df[c].mask(np.isinf(v))
    return df


def add_cols(df, new, dtype=None):
    """
    Insert new columns into df in place (no full-table copy, unlike pd.concat).
    `new` is a dict {name: array or Series}. If dtype is given, float values are cast to it.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        for name, v in new.items():
            v = v.to_numpy() if isinstance(v, pd.Series) else np.asarray(v)
            if dtype is not None and v.dtype.kind == "f":
                v = v.astype(dtype)               # only float columns are cast
            df[name] = v
    return df


def add_group_diff(df, key, cols, out_dtype=np.float32):
    """
    For each column c, compare every row with the previous row of the SAME key
    (the table must already be sorted by key + time):
        c_diff      = x - x_previous
        c_pctchange = (x_previous - x) / x_previous
    First row of each key -> NaN.  Same result as ONODERA's row-by-row loop,
    but vectorised (seconds instead of hours). Columns are added in place.
    """
    k = df[key].to_numpy()
    same = np.zeros(len(df), dtype=bool)
    same[1:] = k[1:] == k[:-1]
    names = []
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
        for c in cols:
            x = df[c].to_numpy(dtype=np.float64, na_value=np.nan)
            xb = np.empty_like(x)
            xb[0] = np.nan
            xb[1:] = x[:-1]
            df[f"{c}_diff"] = np.where(same, x - xb, np.nan).astype(out_dtype)
            df[f"{c}_pctchange"] = np.where(same, (xb - x) / xb, np.nan).astype(out_dtype)
            names += [f"{c}_diff", f"{c}_pctchange"]
    return df, names


# =============================================================================
# Logging
# =============================================================================
@contextmanager
def timer(title):
    t0 = time.time()
    print(f"[start] {title}", flush=True)
    yield
    print(f"[done ] {title}  ({(time.time() - t0) / 60:.1f} min)", flush=True)


def mem_mb(df):
    return df.memory_usage(deep=False).sum() / 1024 ** 2
