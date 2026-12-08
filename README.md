# Home Credit Default Risk

Term project for our ML course at UT Austin.
## Results

ROC AUC from 5-fold cross-validation on the 307,511 training applicants, averaged over the folds:

| Model | ROC AUC |
|---|---|
| Mixture of experts | 0.7982 |
| CatBoost | 0.7980 |
| LightGBM | 0.7978 |
| XGBoost | 0.7976 |
| Neural network (HRSN) | 0.7956 |
| Random forest | 0.7795 |
| Best blend (nested CV) | 0.7992 |

## Repository layout

- `code/`: feature engineering, LightGBM, mixture of experts, lending decisions and explanations.
  `pipeline.ipynb` runs all of it and contains the outputs from our run.
  - `stage_a.py` to `stage_d.py`: cleaning, feature generation (about 84,000 candidates) and
    feature selection down to 600.
  - `final_model.py`: exports the 600-feature dataset and trains LightGBM on all applicants.
  - `moe.py`: two-stage mixture of experts.
  - `decision.py`: probability calibration and the approve/review/decline optimisation.
  - `explain.py`: gives the top reasons behind each declined or reviewed applicant, from SHAP
    values of the LightGBM models.
- `models/`: one folder per model. The `results/` folders hold each model's out-of-fold predictions
  for the 307,511 training applicants and, except for the mixture of experts, its test-set
  predictions. The notebooks in these folders import the code from `code/`.
  - `lightgbm/`: notebook with the LightGBM cells from `code/pipeline.ipynb` and their outputs.
    `results/` holds the cross-validation results for 300, 600 and 800 features.
  - `xgboost/`: XGBoost on the 600 features (Colab notebook with outputs).
  - `mixture_of_experts/`: notebook with the mixture-of-experts cells from `code/pipeline.ipynb`
    and their outputs; `results/` has the out-of-fold predictions of every gate (G3 is the one we
    report).
  - `catboost/`: CatBoost, with its own feature engineering. The HRSN neural network is in
    `catboost/nn/`, with its results in `nn/results/`.
  - `random_forest/`: scikit-learn random forest on the 600 features.
  - `meta_learner/`: blends of the six models' out-of-fold predictions, scored with nested
    cross-validation; `results/` has the leaderboards and the best blends.
- `decision/`: notebook with the calibration and approve/review/decline cells from
  `code/pipeline.ipynb` and their outputs.
- `results/feature_selection/`: the feature ranking and the fold assignment used by LightGBM,
  XGBoost, the mixture of experts, the random forest and the meta-learner.

## Requirements

Python 3.11 or later:

```
pip install -r requirements.txt
```

The feature pipeline needs about 16 GB of RAM. CatBoost, XGBoost and the HRSN were trained on GPUs.

## Data

Download the data from https://www.kaggle.com/c/home-credit-default-risk/data and put these files in
a `data/` folder at the top of the repository:

```
application_train.csv   application_test.csv   bureau.csv            bureau_balance.csv
previous_application.csv   POS_CASH_balance.csv   installments_payments.csv   credit_card_balance.csv
```

Generated files go to `work/` (about 25 GB at most). The environment variables `HC_DATA_DIR` and
`HC_WORK_DIR` change these locations. The CatBoost and HRSN code reads the raw files from
`$HC_CB_ROOT/data/raw/`.

## Running

Open `code/pipeline.ipynb` and run the cells in order.

The other models are run separately:

- LightGBM: `models/lightgbm/home_credit_lightgbm.ipynb` repeats the LightGBM steps of the main
  notebook on their own. It needs stages A to C and rounds 1 and 2 of feature selection first.
- Mixture of experts and lending decisions: `models/mixture_of_experts/home_credit_moe.ipynb` and
  `decision/lending_decisions.ipynb` repeat those steps of the main notebook. Run them after
  LightGBM.
- XGBoost: open `models/xgboost/home_credit_xgboost.ipynb` in Colab with a GPU. It reads the
  600-feature export from `work/final/`.
- CatBoost: in `models/catboost/`, run `python features.py`, then `python final.py`. `exp.py` runs
  the optimised version.
- HRSN: in `models/catboost/`, run `python features_v2.py`, `python nn/build_relational.py`, then
  `python nn/hrsn.py`.
- Random forest: `models/random_forest/train_rf.py`.
- Meta-learner: `python models/meta_learner/meta_ensemble.py --both`.

