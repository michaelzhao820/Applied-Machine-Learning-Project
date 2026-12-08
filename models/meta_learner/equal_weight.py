#!/usr/bin/env python
"""
Equal-weight baseline: for ALL 63 subsets, combine the base models with equal
weights (no fitting, so no leakage -- the OOF AUC is already honest).

Two flavors per subset:
  * rank  : mean of rank-normalized OOF scores  (scale-free; matches meta_ensemble)
  * prob  : mean of the raw predicted probabilities

Outputs (meta/results/):
  leaderboard_equal.csv, meta_best_equal.json, meta_submission_equal.csv
"""
from __future__ import annotations
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import meta_ensemble as M

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def main():
    oof, y, fold, test = M.load_data()
    yv = y.values
    R = M.rank_normalize(oof.values)      # OOF ranks
    Rt = M.rank_normalize(test.values)    # test ranks
    P = oof.values                        # raw probs

    rows = []
    for r in range(1, len(M.MODELS) + 1):
        for idx in itertools.combinations(range(len(M.MODELS)), r):
            names = [M.MODELS[j] for j in idx]
            auc_rank = roc_auc_score(yv, R[:, idx].mean(1))
            auc_prob = roc_auc_score(yv, P[:, idx].mean(1))
            rows.append(dict(k=r, models="+".join(names),
                             equal_rank_auc=auc_rank, equal_prob_auc=auc_prob))
    lb = pd.DataFrame(rows).sort_values("equal_rank_auc", ascending=False).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    lb.to_csv(OUT / "leaderboard_equal.csv", index=False)

    best = lb.iloc[0]
    bnames = best["models"].split("+")
    bidx = [M.MODELS.index(n) for n in bnames]
    print(f"Equal-weight BEST ({best['k']} models): {best['models']}")
    print(f"  rank-avg AUC = {best['equal_rank_auc']:.5f}   prob-avg AUC = {best['equal_prob_auc']:.5f}")

    # submission from the equal rank-average of the winning subset
    score = Rt[:, bidx].mean(1)
    sub = pd.DataFrame({"SK_ID_CURR": test.index,
                        "TARGET": (score - score.min()) / (score.max() - score.min())})
    sub.to_csv(OUT / "meta_submission_equal.csv", index=False)
    json.dump(dict(method="equal_weight_rank_average", best_subset=bnames,
                   equal_rank_auc=float(best["equal_rank_auc"]),
                   equal_prob_auc=float(best["equal_prob_auc"]),
                   note="equal weights; no fitting so OOF AUC is leak-free"),
              open(OUT / "meta_best_equal.json", "w"), indent=2)

    print("\nTop 8 (equal, rank-avg):")
    print(lb.head(8).to_string(index=False))
    print("\nAll-six equal blend:")
    print(lb[lb.k == 6].to_string(index=False))


if __name__ == "__main__":
    main()
