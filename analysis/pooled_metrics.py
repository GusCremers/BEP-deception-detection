"""Table C1: pooled PR-AUC, precision and recall of the main models in both datasets.

Pooled means one precision-recall curve and one confusion matrix over all test folds together. Precision and
recall are for lies (DECOUR: false utterances), at the threshold chosen in each training fold.
Needs the out-of-fold files of both baseline scripts and of experiments/run_groups.py. The transformer rows come
from the transformer summaries (training seed 42).
Run from the project root:  python analysis/pooled_metrics.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
BASELINES = {"majority": "Majority model", "length_only": "Length model"}
GROUP_MODELS = {"baseline": "Single-statement model", "CTX": "+ Earlier turns", "QST": "+ Questions",
                "LIS": "+ Listener's reply", "POS": "+ Position and role", "DEV": "+ Speaker deviation",
                "ALL": "+ All five kinds"}
TRANSFORMERS = {"noctx": "Transformer, target alone", "ctx": "Transformer, with earlier turns"}
TRANSFORMER_SUMMARIES = {"diplomacy": "transformer_diplomacy_v2_summary.json",
                         "decour": "transformer_decour_summary.json"}


def pooled(y, score, prediction):
    return {"pooled_pr_auc": average_precision_score(y, score),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction)}


def baseline_rows(dataset):
    if dataset == "diplomacy":
        df = pd.read_csv(RESULTS_DIR / "diplomacy_baseline_oof_per_model_v2grid.csv")
        runs = {code: (d.lie, d.score, d.prediction) for code, d in df.groupby("model")}
    else:
        df = pd.read_csv(RESULTS_DIR / "decour_baseline_oof_loso_v2.csv")
        runs = {code: (df.y, df[f"score_{code}"], df[f"pred_{code}"]) for code in BASELINES}
    return [{"model": name} | pooled(*runs[code]) for code, name in BASELINES.items()]


def group_rows(dataset):
    df = pd.read_csv(RESULTS_DIR / f"groups_{dataset}_oof_v2.csv")
    return [{"model": name} | pooled(df.y, df[f"score_{code}"], df[f"pred_{code}"])
            for code, name in GROUP_MODELS.items()]


def transformer_rows(dataset):
    summary = json.loads((RESULTS_DIR / TRANSFORMER_SUMMARIES[dataset]).read_text(encoding="utf-8"))
    columns = ("pooled_pr_auc", "precision", "recall")
    return [{"model": name} | {c: summary["table_a"][code][c] for c in columns}
            for code, name in TRANSFORMERS.items()]


def main():
    rows = [{"dataset": dataset} | row for dataset in ("diplomacy", "decour")
            for row in baseline_rows(dataset) + group_rows(dataset) + transformer_rows(dataset)]
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format="%.3f"))
    table.to_csv(RESULTS_DIR / "table_c1_pooled_metrics.csv", index=False)


if __name__ == "__main__":
    main()
