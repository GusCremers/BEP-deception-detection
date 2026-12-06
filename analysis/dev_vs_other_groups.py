"""Does DEV beat QST and LIS directly? Paired per-fold PR-AUC differences from the feature-group results
(experiments/run_groups.py), no retraining. DEV_m5 is the robustness version of DEV.

Run from the project root:  python analysis/dev_vs_other_groups.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.core import cluster_resamples, paired_per_fold_difference  # noqa: E402

RESULTS_DIR = ROOT / "results"
COMPARISONS = [("DEV", "QST"), ("DEV", "LIS"), ("DEV_m5", "QST"), ("DEV_m5", "LIS")]


def compare(dataset):
    per_fold = pd.read_csv(RESULTS_DIR / f"groups_{dataset}_per_fold_v2.csv", dtype={"group": str})
    pr_auc = per_fold.pivot(index="group", columns="model", values="pr_auc")
    resamples = cluster_resamples(pr_auc.index)
    rows = []
    for a, b in COMPARISONS:
        d = paired_per_fold_difference(pr_auc[a], pr_auc[b], pr_auc.index, resamples)
        low, high = d["ci95"]
        verdict = f"{a} better" if low > 0 else f"{a} worse" if high < 0 else "no clear answer"
        rows.append({"dataset": dataset, "comparison": f"{a} - {b}", "mean": d["mean"], "ci_low": low,
                     "ci_high": high, "n_ahead": d["n_folds_a_ahead"], "n_folds": d["n_folds"], "verdict": verdict})
    return rows


def main():
    table = pd.DataFrame([row for dataset in ["diplomacy", "decour"] for row in compare(dataset)])
    print(table.to_string(index=False, float_format="%.3f"))
    table.to_csv(RESULTS_DIR / "dev_vs_other_groups.csv", index=False)


if __name__ == "__main__":
    main()
