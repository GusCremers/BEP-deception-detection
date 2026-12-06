"""Single-statement baselines on Diplomacy (Peskov et al., 2020): majority, length only and TF-IDF + LR.

Leave-one-game-out CV (12 folds) and the official train/validation/test split, a shuffled-label check,
paired differences between the models, and the fixed "Kim settings" (no tuning) on the official split.
Positive class = lie. Run from the project root:  python baselines/diplomacy_tfidf_lr.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loaders.diplomacy import check_expected_counts, load_diplomacy  # noqa: E402
from pipeline.core import (C_GRID, INNER_FOLDS, N_BOOTSTRAP, SEED, best_threshold, ci95,  # noqa: E402
                           cluster_resamples, git_state, grouped_outer_cv, length_lr, model_input, paired_difference,
                           paired_per_fold_difference, save_json, shuffle_within_groups, tfidf_lr, versions)

RESULTS_DIR = ROOT / "results"
SUFFIX = "_v2grid"
SHUFFLE_TOLERANCE = 0.02  # shuffled-label PR-AUC may be at most this much above the base rate
MODELS = {"majority": None, "length_only": length_lr, "tfidf_lr": tfidf_lr}
METRICS = ["lie_f1_tuned", "lie_f1_05", "pr_auc", "macro_f1", "roc_auc"]


def metrics(y, scores, predictions):
    return {
        "lie_f1_tuned": f1_score(y, predictions, zero_division=0),
        "lie_f1_05": f1_score(y, scores >= 0.5, zero_division=0),
        "pr_auc": average_precision_score(y, scores),
        "macro_f1": f1_score(y, predictions, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
    }


def leave_one_game_out(df, y, model_name):
    scores, predictions, folds = grouped_outer_cv(MODELS[model_name], model_input(df), y, df.game_id.to_numpy())
    folds = folds.rename(columns={"group": "game", "n": "n_messages", "n_pos": "n_lies", "f1": "lie_f1"})
    folds["game"] = folds.game.astype(int)
    return scores, predictions, folds[["game", "n_messages", "n_lies", "lie_f1", "pr_auc", "C", "threshold"]]


def official_split(df, model_name):
    """C and threshold chosen on validation (game 11), evaluated once on test (games 4 and 12)."""
    make_model = MODELS[model_name]
    train, val, test = (df[df.split == s] for s in ["train", "validation", "test"])
    if make_model is None:
        C, threshold, test_scores = None, 0.5, np.zeros(len(test))
    else:
        best_C, best_ap, best_val_scores = None, -1.0, None
        for C in C_GRID:
            val_scores = make_model(C).fit(train.text, train.lie).predict_proba(val.text)[:, 1]
            ap = average_precision_score(val.lie, val_scores)
            if ap > best_ap:
                best_C, best_ap, best_val_scores = C, ap, val_scores
        C, threshold = best_C, best_threshold(val.lie, best_val_scores)
        test_scores = make_model(C).fit(train.text, train.lie).predict_proba(test.text)[:, 1]
    y_test = test.lie.to_numpy()
    return {"C": C, "threshold": threshold, "n_test_messages": len(test), "n_test_lies": int(y_test.sum()),
            "test_base_rate": float(y_test.mean()),
            **metrics(y_test, test_scores, (test_scores >= threshold).astype(int))}


def kim_settings():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000)),
        ("lr", LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000, random_state=SEED)),
    ])


def kim_official_split(df):
    """Kim settings trained on train, tested at threshold 0.5, 0.40 and the best threshold on validation."""
    train, val, test = (df[df.split == s] for s in ["train", "validation", "test"])
    model = kim_settings().fit(train.text, train.lie)
    val_best = best_threshold(val.lie, model.predict_proba(val.text)[:, 1])
    test_scores = model.predict_proba(test.text)[:, 1]
    rows = []
    for name, threshold in [("0.5", 0.5), ("0.40", 0.40), ("validation_best", val_best)]:
        predictions = (test_scores >= threshold).astype(int)
        rows.append({"threshold_rule": name, "threshold": threshold,
                     "lie_f1": f1_score(test.lie, predictions, zero_division=0),
                     "pr_auc": average_precision_score(test.lie, test_scores),
                     "accuracy": accuracy_score(test.lie, predictions),
                     "balanced_accuracy": balanced_accuracy_score(test.lie, predictions)})
    return pd.DataFrame(rows)


def paired_per_fold(logo, a, b):
    fa, fb = (pd.DataFrame(logo[m]["per_fold"]) for m in (a, b))
    games = fa.game.to_numpy()
    return paired_per_fold_difference(fa.pr_auc.to_numpy(), fb.pr_auc.to_numpy(), games, cluster_resamples(games))


def main():
    git = git_state()
    df = load_diplomacy(ROOT / "data")
    check_expected_counts(df)
    y, games = df.lie.to_numpy(), df.game_id.to_numpy()
    base_rate = float(y.mean())

    # shuffled labels first: a PR-AUC clearly above the base rate would mean leakage
    y_shuffled = shuffle_within_groups(y, games, SEED)
    shuffled_scores, _, _ = leave_one_game_out(df, y_shuffled, "tfidf_lr")
    shuffled_pr_auc = float(average_precision_score(y_shuffled, shuffled_scores))
    print(f"shuffled labels: PR-AUC {shuffled_pr_auc:.3f} (base rate {base_rate:.3f})")
    if shuffled_pr_auc > base_rate + SHUFFLE_TOLERANCE:
        raise SystemExit("shuffled-label PR-AUC is above the base rate: possible leakage")

    resamples = cluster_resamples(games)
    logo, replicates = {}, {}
    for name in MODELS:
        scores, predictions, folds = leave_one_game_out(df, y, name)
        replicates[name] = pd.DataFrame([metrics(y[idx], scores[idx], predictions[idx]) for idx in resamples])
        logo[name] = {"pooled": metrics(y, scores, predictions),
                      "ci95": {m: ci95(replicates[name][m]) for m in METRICS},
                      "per_fold_mean_sd": {m: [float(folds[m].mean()), float(folds[m].std())]
                                           for m in ["lie_f1", "pr_auc"]},
                      "per_fold": folds.to_dict(orient="records")}
        print(f"{name:<12} mean per-fold PR-AUC {folds.pr_auc.mean():.3f} | "
              f"pooled PR-AUC {logo[name]['pooled']['pr_auc']:.3f}")
        if name == "tfidf_lr":
            oof = df[["game_id", "conversation_id", "message_index", "lie"]].assign(
                score=scores, prediction=predictions, fold=games)

    paired = {m: paired_difference(replicates["tfidf_lr"], replicates["length_only"], m)
              for m in ["pr_auc", "lie_f1_tuned"]}
    paired_folds = {f"tfidf_lr_minus_{b}": paired_per_fold(logo, "tfidf_lr", b) for b in ["length_only", "majority"]}
    for k, d in paired_folds.items():
        print(f"{k}: {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}], "
              f"ahead in {d['n_folds_a_ahead']} of {d['n_folds']} games")
    official = {name: official_split(df, name) for name in MODELS}
    kim = kim_official_split(df)
    print("official split, PR-AUC:", {name: round(r["pr_auc"], 3) for name, r in official.items()})

    summary = {
        "git": git,
        "settings": {"seed": SEED, "C_grid": C_GRID, "inner_cv": f"GroupKFold({INNER_FOLDS}) by game",
                     "C_selection": "average precision", "threshold": "max Lie F1 on inner OOF / validation",
                     "bootstrap": f"{N_BOOTSTRAP} resamples of games, percentile 95% CI",
                     "tfidf_lr": str(tfidf_lr(1.0).get_params()["steps"]),
                     "length_only": "LogisticRegression(balanced, liblinear) on log(1 + number of words)"},
        "versions": versions(),
        "data": {"n_messages": len(df), "n_lies": int(y.sum()), "base_rate": base_rate,
                 "n_games": int(len(np.unique(games))),
                 "n_conversations": df.attrs["n_conversations"],
                 "n_empty_conversations": df.attrs["n_empty_conversations"]},
        "shuffled_label_check": {"pr_auc": shuffled_pr_auc, "base_rate": base_rate,
                                 "tolerance": SHUFFLE_TOLERANCE, "passed": True},
        "leave_one_game_out": logo,
        "paired_difference_tfidf_lr_minus_length_only": paired,
        "paired_per_fold_pr_auc": paired_folds,
        "official_split": official,
        "kim_settings_official_split": {"settings": str(kim_settings().get_params()["steps"]),
                                        "results": kim.to_dict(orient="records")},
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    oof.to_csv(RESULTS_DIR / f"diplomacy_baseline_oof{SUFFIX}.csv", index=False)
    save_json(RESULTS_DIR / f"diplomacy_baseline_summary{SUFFIX}.json", summary)


if __name__ == "__main__":
    main()
