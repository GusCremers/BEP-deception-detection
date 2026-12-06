"""Single-statement baselines on DECOUR (Fornaciari & Poesio, 2012): majority, length only and TF-IDF + LR,
with the same settings as the Diplomacy baseline. Positive class: "false"; "true" and "uncertain" are 0.

Runs: leave-one-subject-out (main), leave-one-hearing-out, a shuffled-label check (labels shuffled within
hearings) and a robustness run without the "uncertain" utterances (TF-IDF + LR only).
Run from the project root:  python baselines/decour_tfidf_lr.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loaders.decour import check_expected_counts, load_decour, load_decour_turns  # noqa: E402
from pipeline.core import (C_GRID, INNER_FOLDS, N_BOOTSTRAP, SEED, c_edge_warnings, cluster_resamples,  # noqa: E402
                           expected_random_pr_auc, git_state, grouped_outer_cv, length_lr, model_input,
                           paired_per_fold_difference, save_json, shuffle_within_groups, tfidf_lr, versions)

DATA_DIR = ROOT / "data" / "decour" / "DECOUR_2012_original"
RESULTS_DIR = ROOT / "results"
SUFFIX = "_v2"
MODELS = {"majority": None, "length_only": length_lr, "tfidf_lr": tfidf_lr}
SPLITS = {"loso": ("subject_id", "leave-one-subject-out"), "loho": ("hearing_id", "leave-one-hearing-out")}
ID_COLUMNS = ["hearing_id", "subject_id", "subject_type", "turn_index", "utt_index_in_turn", "utt_index_in_hearing",
              "exchange_index", "questioner", "label", "y"]
SHUFFLE_TOLERANCE = 0.02
EDGE_WARNING_SHARE = 0.25


def pooled_metrics(y, scores, predictions):
    """Metrics on all out-of-fold predictions together; precision, recall and F1 are for the false class."""
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, predictions, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0  # the majority model predicts nothing as false
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"pr_auc": float(average_precision_score(y, scores)), "false_f1": f1, "false_precision": precision,
            "false_recall": recall, "accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
            "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}, "precision_undefined": tp + fp == 0}


def c_summary(folds):
    chosen = folds.C.dropna()
    at_low, at_high = int((chosen == C_GRID[0]).sum()), int((chosen == C_GRID[-1]).sum())
    share = (at_low + at_high) / len(chosen)
    return {"counts": {str(c): int((chosen == c).sum()) for c in C_GRID}, "n_at_lowest": at_low,
            "n_at_highest": at_high, "share_at_edge": share, "edge_warning": bool(share >= EDGE_WARNING_SHARE)}


def run_cv(df, y, run, split, model_names):
    """Outer CV for the given models. Returns {model: (scores, predictions)} and the per-fold table."""
    group_col = SPLITS[split][0]
    X = model_input(df)
    fold_subject = df.groupby(group_col).subject_id.first()
    fold_hearings = df.groupby(group_col).hearing_id.apply(lambda h: "+".join(sorted(h.unique())))
    out, fold_tables = {}, []
    for name in model_names:
        print(f"  {run} / {split} / {name}", flush=True)
        scores, predictions, folds = grouped_outer_cv(MODELS[name], X, y, df[group_col].to_numpy())
        folds = folds.rename(columns={"group": "fold", "n_pos": "n_false", "f1": "false_f1"})
        folds["C"] = folds.C.astype(float)
        folds.insert(1, "subject_id", folds.fold.map(fold_subject))
        folds.insert(2, "hearing_ids", folds.fold.map(fold_hearings))
        folds.insert(0, "model", name)
        folds.insert(0, "split", split)
        folds.insert(0, "run", run)
        out[name] = (scores, predictions)
        fold_tables.append(folds)
    return out, pd.concat(fold_tables, ignore_index=True)


def summarise(y, results, folds):
    summary = {}
    for name, (scores, predictions) in results.items():
        f = folds[folds.model == name]
        summary[name] = {
            "n_folds": int(len(f)),
            "mean_per_fold_pr_auc": float(f.pr_auc.mean()), "sd_per_fold_pr_auc": float(f.pr_auc.std()),
            "mean_per_fold_base_rate": float(f.base_rate.mean()),
            "mean_per_fold_false_f1": float(f.false_f1.mean()),
            "pooled": pooled_metrics(y, scores, predictions),
            "pooled_base_rate": float(y.mean()),
        }
        if name != "majority":
            summary[name]["C_choice"] = c_summary(f)
    return summary


def paired(folds, a, b):
    """Per-fold PR-AUC difference a - b; the bootstrap resamples subjects (a subject can have 2 hearings)."""
    fa, fb = (folds[folds.model == m].set_index("fold") for m in (a, b))
    fold_subjects = fa.subject_id.to_numpy()
    return paired_per_fold_difference(fa.pr_auc.to_numpy(), fb.pr_auc.to_numpy(), fold_subjects,
                                      cluster_resamples(fold_subjects))


def main():
    git = git_state()
    df = load_decour(DATA_DIR)
    check_table = check_expected_counts(df, load_decour_turns(DATA_DIR))
    y = df.y.to_numpy()
    all_folds, summary = [], {}
    oof = {split: df[ID_COLUMNS].copy() for split in SPLITS}

    # shuffled labels first: a PR-AUC clearly above the base rate would mean leakage
    y_shuffled = shuffle_within_groups(y, df.hearing_id.to_numpy(), SEED)
    res, folds = run_cv(df, y_shuffled, "shuffled", "loso", ["tfidf_lr"])
    all_folds.append(folds)
    shuffled = summarise(y_shuffled, res, folds)["tfidf_lr"]
    shuffled["expected_mean_per_fold_pr_auc_random_scores"] = expected_random_pr_auc(y_shuffled,
                                                                                     df.subject_id.to_numpy())
    shuffled["tolerance"] = SHUFFLE_TOLERANCE
    shuffled["passed"] = bool(shuffled["pooled"]["pr_auc"] <= shuffled["pooled_base_rate"] + SHUFFLE_TOLERANCE)
    oof["loso"]["y_shuffled"] = y_shuffled
    oof["loso"]["score_tfidf_lr_shuffled"], oof["loso"]["pred_tfidf_lr_shuffled"] = res["tfidf_lr"]
    print(f"shuffled labels: pooled PR-AUC {shuffled['pooled']['pr_auc']:.3f} "
          f"(base rate {shuffled['pooled_base_rate']:.3f})")
    if not shuffled["passed"]:
        raise SystemExit("shuffled-label PR-AUC is above the base rate: possible leakage")

    for split, (group_col, description) in SPLITS.items():
        res, folds = run_cv(df, y, "main" if split == "loso" else "loho", split, list(MODELS))
        all_folds.append(folds)
        for name, (scores, predictions) in res.items():
            oof[split][f"score_{name}"], oof[split][f"pred_{name}"] = scores, predictions
        oof[split].insert(len(ID_COLUMNS), "fold", df[group_col].to_numpy())
        smallest = (folds[folds.model == "tfidf_lr"].sort_values(["n", "fold"])
                    .head(5)[["fold", "subject_id", "hearing_ids", "n", "n_false", "base_rate"]])
        summary[split] = {
            "description": description, "outer_groups": group_col, "inner_groups": group_col,
            "models": summarise(y, res, folds),
            "paired_per_fold_pr_auc": {"tfidf_lr_minus_length_only": paired(folds, "tfidf_lr", "length_only"),
                                       "tfidf_lr_minus_majority": paired(folds, "tfidf_lr", "majority")},
            "smallest_folds": smallest.to_dict(orient="records"),
        }
        for name, s in summary[split]["models"].items():
            print(f"{split} {name:<12} mean per-fold PR-AUC {s['mean_per_fold_pr_auc']:.3f} "
                  f"(mean base rate {s['mean_per_fold_base_rate']:.3f})")

    # robustness: without "uncertain", so false vs true
    keep = (df.label != "uncertain").to_numpy()
    sub = df[keep].reset_index(drop=True)
    res, folds = run_cv(sub, sub.y.to_numpy(), "no_uncertain", "loso", ["tfidf_lr"])
    all_folds.append(folds)
    robustness = summarise(sub.y.to_numpy(), res, folds)["tfidf_lr"]
    robustness["n_utterances"], robustness["n_false"] = int(len(sub)), int(sub.y.sum())
    for col, values in zip(["score_tfidf_lr_no_uncertain", "pred_tfidf_lr_no_uncertain"], res["tfidf_lr"]):
        oof["loso"][col] = np.nan
        oof["loso"].loc[keep, col] = values
    print(f"without uncertain: mean per-fold PR-AUC {robustness['mean_per_fold_pr_auc']:.3f}")

    tuned = {f"{run}/{m}": summary[split]["models"][m]
             for run, split in [("main", "loso"), ("loho", "loho")] for m in ["length_only", "tfidf_lr"]}
    tuned.update({"shuffled/tfidf_lr": shuffled, "no_uncertain/tfidf_lr": robustness})
    warnings = [w for k, s in tuned.items()
                for w in c_edge_warnings({k: s["C_choice"]["counts"]}, s["n_folds"], EDGE_WARNING_SHARE)]
    for w in warnings:
        print("WARNING:", w)

    RESULTS_DIR.mkdir(exist_ok=True)
    oof["loso"].to_csv(RESULTS_DIR / f"decour_baseline_oof_loso{SUFFIX}.csv", index=False)
    oof["loho"].to_csv(RESULTS_DIR / f"decour_baseline_oof_loho{SUFFIX}.csv", index=False)
    pd.concat(all_folds, ignore_index=True).to_csv(RESULTS_DIR / f"decour_baseline_per_fold{SUFFIX}.csv",
                                                   index=False)
    save_json(RESULTS_DIR / f"decour_baseline_summary{SUFFIX}.json", {
        "git": git,
        "settings": {"seed": SEED, "C_grid": C_GRID, "inner_cv": f"GroupKFold({INNER_FOLDS}) by the outer group",
                     "C_selection": "average precision of inner out-of-fold scores",
                     "threshold": "max F1 of the false class on inner out-of-fold scores",
                     "tfidf_lr": str(tfidf_lr(1.0).get_params()["steps"]),
                     "length_only": "LogisticRegression(balanced, liblinear) on log(1 + number of tokens)",
                     "text": "anonymised token layer",
                     "bootstrap": f"{N_BOOTSTRAP} resamples of subjects (seed {SEED}), percentile 95% CI",
                     "shuffled_labels": f"shuffled within each hearing (seed {SEED})",
                     "shuffle_tolerance": SHUFFLE_TOLERANCE, "edge_warning_share": EDGE_WARNING_SHARE},
        "versions": versions(),
        "data": {"n_utterances": len(df), "n_false": int(y.sum()), "base_rate": float(y.mean()),
                 "label_counts": df.label.value_counts().to_dict(), "n_hearings": int(df.hearing_id.nunique()),
                 "n_subjects": int(df.subject_id.nunique()),
                 "loader_checks": check_table.to_dict(orient="records")},
        "shuffled_label_check": shuffled,
        "leave_one_subject_out": summary["loso"],
        "leave_one_hearing_out": summary["loho"],
        "robustness_no_uncertain": {"note": "'uncertain' removed from training and test; false vs true; "
                                            "leave-one-subject-out; TF-IDF + LR only", **robustness},
        "warnings": warnings,
    })


if __name__ == "__main__":
    main()
