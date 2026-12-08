"""
Two figures for the Feature Engineering / Feature Selection section of the report.

  fig_feature_counts.pdf : original columns (red) and new columns (green) per source table
  fig_top5_features.pdf  : top-5 features by importance (normalized splits + normalized gain)

Run from the code folder (same place as config.py):   python plot_features.py
Reads only file headers / Parquet metadata, so it is fast and uses little memory.
"""
import re
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq

import config

RED, GREEN, INK, MUTED = "#C9453B", "#3C9A5F", "#333F48", "#68757D"
ID_COLS = {"SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU", "TARGET"}

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


# -----------------------------------------------------------------------------
# Figure 1: original vs. new columns per table
# -----------------------------------------------------------------------------
def source_table(group):
    """Feature group (file prefix such as f101_approved) -> table it was built from."""
    n = int(re.match(r"f(\d+)", group).group(1))
    if n in (398, 702):
        return "Model-based"
    if n == 701:
        return "Cross-table"
    if n < 100:
        return "application"
    return {1: "previous_application", 2: "POS_CASH_balance", 3: "installments_payments",
            4: "credit_card_balance", 5: "bureau", 6: "bureau_balance"}[n // 100]


def feature_counts():
    feats = Counter()
    for f in (config.WORK_DIR / "features").glob("*_train.parquet"):
        feats[source_table(f.name.split("__")[0])] += pq.ParquetFile(f).metadata.num_columns

    def n_raw(name):
        cols = pd.read_csv(config.DATA_DIR / f"{name}.csv", nrows=0).columns
        return len([c for c in cols if c not in ID_COLS])

    order = ["application", "previous_application", "POS_CASH_balance", "installments_payments",
             "credit_card_balance", "bureau", "bureau_balance", "Model-based"]   # the 20 cross-table features are not shown
    rows = []
    for t in order:
        orig = n_raw("application_train") if t == "application" else (0 if t == "Model-based" else n_raw(t))
        # application keeps its original columns, so "new" = features - original;
        # every column built from a history table is new (the raw rows are aggregated away)
        new = feats[t] - orig if t == "application" else feats[t]
        rows.append((t, orig, new))
    df = pd.DataFrame(rows, columns=["table", "original", "new"])
    print(df.to_string(index=False))
    print(f"\nTotal features after engineering: {sum(feats.values()):,}")
    return df


def plot_feature_counts(df, out="fig_feature_counts.pdf", log=True):
    fig, ax = plt.subplots(figsize=(3.25, 2.6))
    x = range(len(df))
    ax.bar(x, df["original"], color=RED, width=0.65, label="Original columns")
    ax.bar(x, df["new"], bottom=df["original"], color=GREEN, width=0.65, label="New columns")
    for i, (o, n) in enumerate(zip(df["original"], df["new"])):
        tot = o + n
        lab = f"{tot / 1000:.1f}k" if tot >= 1000 else f"{tot}"
        ax.text(i, tot * (1.15 if log else 1.01), lab, ha="center", va="bottom", fontsize=6, color=INK)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(1, df[["original", "new"]].sum(axis=1).max() * 4)
    ax.set_xticks(list(x))
    ax.set_xticklabels([t.replace("_", "\\_") if plt.rcParams["text.usetex"] else t for t in df["table"]],
                       rotation=40, ha="right", fontsize=6.5)
    ax.set_ylabel("Number of columns" + (" (log scale)" if log else ""))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    print("saved", out)


# -----------------------------------------------------------------------------
# Figure 2: top-5 features
# -----------------------------------------------------------------------------
LABELS = {
    "f002_ORGANIZATION_TYPE": "Employer organization type",
    "f001_EXT_SOURCES_mean": "External scores: mean",
    "f702_prev_y_mean": "Risk of previous applications: mean",
    "f702_prev_y_max": "Risk of previous applications: max",
    "f001_EXT_SOURCES_sum": "External scores: sum",
}


def plot_top5(out="fig_top5_features.pdf"):
    rank = pd.read_csv(config.WORK_DIR / "selection" / "ranking.csv")
    top = rank.sort_values("total", ascending=False).head(5).iloc[::-1]   # largest at the top
    labels = [LABELS.get(f, f) for f in top["feature"]]
    print(top[["feature", "split_n", "gain_n", "total"]].iloc[::-1].to_string(index=False))

    fig, ax = plt.subplots(figsize=(3.25, 1.8))
    ax.barh(labels, top["total"], color=GREEN, height=0.6)
    for y, v in enumerate(top["total"]):
        ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=7, color=INK)
    ax.set_xlabel("Importance (normalized splits + normalized gain)")
    ax.set_xlim(0, top["total"].max() * 1.15)
    ax.set_xticks([0, 0.5, 1.0, 1.5])
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    plot_feature_counts(feature_counts())
    plot_top5()