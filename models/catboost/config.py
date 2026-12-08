"""Paths and constants for the CatBoost part (all on local disk /home/usr1)."""
import os
from pathlib import Path

SMOKE = bool(os.environ.get("CB_SMOKE"))  # quick end-to-end test on a subsample, outputs to SMOKE_DIR

# Set HC_CB_ROOT to your own folder; it must contain data/raw/ (the 9 CSV files).
ROOT = Path(os.environ.get("HC_CB_ROOT", "/home/usr1/zz22468/ml_project"))
RAW_DIR = ROOT / "data" / "raw"          # Kaggle home-credit-default-risk CSVs
WORK_DIR = ROOT / "work"                 # engineered features (parquet)
CB_DIR = ROOT / "catboost"               # all outputs of this part
if SMOKE:
    CB_DIR = Path(os.environ["CB_SMOKE"])
LOG_DIR = CB_DIR / "logs"

TRAIN_FEAT = WORK_DIR / "features_train.parquet"
TEST_FEAT = WORK_DIR / "features_test.parquet"

ID_COL = "SK_ID_CURR"
TARGET = "TARGET"
FOLD_COL = "fold"
NON_FEATURES = [ID_COL, TARGET, FOLD_COL]

N_FOLDS = 5
SEED = 42
LGBM_REF_AUC = 0.7978  # teammates' LightGBM (different features/folds -> not directly comparable)

for d in (WORK_DIR, CB_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)
