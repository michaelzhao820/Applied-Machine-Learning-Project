"""
Project settings. Edit the values in this file only.

Layout (relative to the repository root):
    data/   <- the 9 raw CSV files
    code/   <- this code + the notebook
    work/   <- everything the pipeline generates (created automatically)
"""
import os
from pathlib import Path

# Repository root; raw data in data/, generated files in work/ (override with environment variables).
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("HC_DATA_DIR", str(PROJECT_DIR / "data")))

# Folder where all generated files are written
WORK_DIR = Path(os.environ.get("HC_WORK_DIR", str(PROJECT_DIR / "work")))

# CPU threads for LightGBM (your laptop: 12 logical processors -> leave 2 free)
N_THREADS = int(os.environ.get("HC_N_THREADS", 10))

# Random seed used everywhere (ONODERA used 71)
SEED = 71

# Rows per chunk when writing big tables (lower it if you run out of memory)
CHUNK_ROWS = 500_000
