"""
Evaluation helpers: ROC AUC + ROC curve for any model or any ready-made predictions.

    import evaluation as ev
    model = ev.load_lgbm(r"C:\\hcdr\\work\\final\\lgbm_full_top600.txt")
    auc, pred = ev.evaluate(model, train)                          # whole training set
    auc, pred = ev.evaluate(model, train[train["fold"] == 0])     # any subset
    ev.plot_roc({"model A": (y_true, pred_a), "model B": (y_true, pred_b)})   # several curves

`data` is a DataFrame with the feature columns and TARGET (e.g. final_model.load_top_n(600)).
Feature columns are used in the order of features_top<N>.csv (the order the models were trained with).
Works with LightGBM boosters, scikit-learn models (predict_proba), XGBoost boosters and CatBoost models.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import config

# colors: fixed order, one per curve (validated categorical palette); text stays in neutral inks
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
NON_FEATURES = {"SK_ID_CURR", "TARGET", "fold"}


def feature_list(n=600):
    """Feature names in training order (rank order) for the top-n export."""
    return pd.read_csv(config.WORK_DIR / "final" / f"features_top{n}.csv")["feature"].tolist()


def load_lgbm(path):
    import lightgbm as lgb
    return lgb.Booster(model_file=str(path))


def load_oof(n=600):
    """Out-of-fold predictions from Round 3 (each applicant predicted by a model that never saw it)."""
    return pd.read_csv(config.WORK_DIR / "selection" / "round3" / f"top{n}" / "oof.csv")


def predict(model, data, feats=None):
    """Probability of default for every row of `data` (DataFrame or numpy array)."""
    if isinstance(data, pd.DataFrame):
        feats = feats or [c for c in data.columns if c not in NON_FEATURES]
        X = data[feats].to_numpy(dtype=np.float32)
    else:
        X = np.asarray(data, dtype=np.float32)
    if hasattr(model, "predict_proba"):                      # scikit-learn, CatBoost, XGBClassifier
        return model.predict_proba(X)[:, 1]
    try:
        import xgboost as xgb
        if isinstance(model, xgb.Booster):
            return model.predict(xgb.DMatrix(X))
    except ImportError:
        pass
    return model.predict(X)                                  # LightGBM Booster


def plot_roc(curves, title="ROC curve", save=None, ax=None):
    """
    curves: {label: (y_true, y_pred)} - one line per entry, AUC shown in the legend.
    Returns {label: AUC}. `save` = file path for a PNG.
    """
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    ax.plot([0, 1], [0, 1], linestyle=(0, (4, 4)), color=MUTED, linewidth=1, label="Random guess (AUC = 0.5)")
    aucs = {}
    for i, (label, (y, p)) in enumerate(curves.items()):
        y, p = np.asarray(y), np.asarray(p)
        fpr, tpr, _ = roc_curve(y, p)
        aucs[label] = roc_auc_score(y, p)
        ax.plot(fpr, tpr, color=SERIES[i % len(SERIES)], linewidth=2,
                label=f"{label} (AUC = {aucs[label]:.4f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("False positive rate (share of good payers flagged)", color=INK)
    ax.set_ylabel("True positive rate (share of defaulters caught)", color=INK)
    ax.set_title(title, color=INK, loc="left", fontsize=12)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK)
    if own:
        fig.tight_layout()
        if save:
            Path(save).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save, dpi=200, bbox_inches="tight")
        plt.show()
    return aucs


def evaluate(model, data, feats=None, label="Model", title=None, plot=True, save=None):
    """
    Predict `data` with `model`, print the ROC AUC and plot the ROC curve.
    `data` must contain TARGET. Returns (auc, predictions).
    """
    y = data["TARGET"].to_numpy()
    p = predict(model, data, feats)
    auc = roc_auc_score(y, p)
    print(f"{label}: ROC AUC = {auc:.5f}  ({len(y):,} applicants, {int(y.sum()):,} defaulters)")
    if plot:
        plot_roc({label: (y, p)}, title=title or f"ROC curve: {label}", save=save)
    return auc, p
