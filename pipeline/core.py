"""Shared code for the TF-IDF + logistic regression models: model builders, leave-one-group-out CV with nested
tuning of C, threshold choice and the cluster bootstrap. Used by both baselines and experiments/run_groups.py.

Feature groups are added through FeatureSpec: extra numeric / categorical columns, another text column
(text_col), or a second text column with its own TF-IDF block (context_col).
"""
import json
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
C_GRID = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
INNER_FOLDS = 5
N_BOOTSTRAP = 2000


@dataclass(frozen=True)
class FeatureSpec:
    text_col: str = "text"
    numeric: tuple = ()
    categorical: tuple = ()
    context_col: str = None

    @property
    def text_only(self):
        return not self.numeric and not self.categorical and self.context_col is None


TEXT_ONLY = FeatureSpec()


def model_input(df, spec=TEXT_ONLY):
    """Array of texts for a text-only spec, otherwise a DataFrame with the columns of the spec."""
    if spec.text_only:
        return df[spec.text_col].to_numpy()
    context = [spec.context_col] if spec.context_col else []
    return df[[spec.text_col, *context, *spec.numeric, *spec.categorical]].reset_index(drop=True)


def take(X, idx):
    return X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]


def logistic_regression(C):
    return LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=1000, random_state=SEED)


def tfidf_vectorizer():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)


def tfidf_lr(C, spec=TEXT_ONLY):
    if spec.text_only:
        return Pipeline([("tfidf", tfidf_vectorizer()), ("lr", logistic_regression(C))])
    blocks = [("tfidf", tfidf_vectorizer(), spec.text_col)]
    if spec.context_col:
        blocks.append(("tfidf_context", tfidf_vectorizer(), spec.context_col))
    if spec.numeric:
        blocks.append(("numeric", StandardScaler(), list(spec.numeric)))
    if spec.categorical:
        blocks.append(("categorical", OneHotEncoder(handle_unknown="ignore"), list(spec.categorical)))
    return Pipeline([("features", ColumnTransformer(blocks)), ("lr", logistic_regression(C))])


def log_word_count(texts):
    return np.log1p([[len(text.split())] for text in texts])


def length_lr(C):
    return Pipeline([("length", FunctionTransformer(log_word_count)), ("lr", logistic_regression(C))])


def best_threshold(y, scores):
    """Threshold with the highest F1 of the positive class (predict positive if score >= threshold)."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])  # the last point of the curve has no threshold


def tune_on_inner_cv(make_model, X, y, groups):
    """C with the best average precision of the inner GroupKFold scores (ties keep the smaller C), and the
    best-F1 threshold on those scores."""
    best_C, best_ap, best_scores = None, -1.0, None
    for C in C_GRID:
        scores = cross_val_predict(make_model(C), X, y, groups=groups, cv=GroupKFold(n_splits=INNER_FOLDS),
                                   method="predict_proba", n_jobs=INNER_FOLDS)[:, 1]
        ap = average_precision_score(y, scores)
        if ap > best_ap:
            best_C, best_ap, best_scores = C, ap, scores
    return best_C, best_threshold(y, best_scores)


def grouped_outer_cv(make_model, X, y, groups):
    """Leave-one-group-out CV, C and threshold tuned on the training groups only.

    make_model(C) returns an unfitted model; None means the majority model (score 0 for every row).
    Returns the out-of-fold scores and predictions and a table with one row per fold.
    """
    groups = np.asarray(groups)
    scores, predictions, folds = np.zeros(len(y)), np.zeros(len(y), dtype=int), []
    for train_idx, test_idx in LeaveOneGroupOut().split(np.zeros(len(y)), y, groups=groups):
        if make_model is None:
            C, threshold, test_scores = None, 0.5, np.zeros(len(test_idx))
        else:
            X_train = take(X, train_idx)
            C, threshold = tune_on_inner_cv(make_model, X_train, y[train_idx], groups[train_idx])
            model = make_model(C).fit(X_train, y[train_idx])
            test_scores = model.predict_proba(take(X, test_idx))[:, 1]
        scores[test_idx] = test_scores
        predictions[test_idx] = test_scores >= threshold
        y_test = y[test_idx]
        folds.append({
            "group": groups[test_idx][0], "n": len(test_idx), "n_pos": int(y_test.sum()),
            "base_rate": float(y_test.mean()),
            "f1": f1_score(y_test, predictions[test_idx], zero_division=0),
            "pr_auc": average_precision_score(y_test, test_scores), "C": C, "threshold": threshold,
        })
    return scores, predictions, pd.DataFrame(folds)


def cluster_resamples(clusters, n_resamples=N_BOOTSTRAP, seed=SEED):
    """Bootstrap resamples of the clusters, each given as the indices of the items in the drawn clusters.
    The same resamples are reused for every model so that paired differences are comparable."""
    clusters = np.asarray(clusters)
    rng = np.random.default_rng(seed)
    unique = np.unique(clusters)
    items_of = {c: np.flatnonzero(clusters == c) for c in unique}
    return [np.concatenate([items_of[c] for c in rng.choice(unique, size=len(unique), replace=True)])
            for _ in range(n_resamples)]


def ci95(values):
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def paired_difference(replicates_a, replicates_b, metric):
    """Model a minus model b over the same bootstrap resamples (one row per resample)."""
    diff = replicates_a[metric].to_numpy() - replicates_b[metric].to_numpy()
    return {"mean": float(diff.mean()), "ci95": ci95(diff), "share_above_0": float((diff > 0).mean())}


def paired_per_fold_difference(values_a, values_b, fold_clusters, resamples):
    """Mean per-fold difference a - b with a bootstrap 95% CI, and the number of folds where a is ahead."""
    diff = np.asarray(values_a, dtype=float) - np.asarray(values_b, dtype=float)
    boot = np.array([diff[idx].mean() for idx in resamples])
    return {"mean": float(diff.mean()), "sd": float(diff.std(ddof=1)), "ci95": ci95(boot),
            "n_folds": int(len(diff)), "n_folds_a_ahead": int((diff > 0).sum()), "n_folds_tied": int((diff == 0).sum()),
            "n_clusters": int(len(np.unique(fold_clusters)))}


def expected_random_pr_auc(y, fold_ids, n_rankings=200, seed=SEED):
    """Mean per-fold PR-AUC of random scores. In small folds this is above the base rate, so it is the
    no-skill reference for the mean per-fold PR-AUC."""
    rng = np.random.default_rng(seed)
    per_fold = []
    for f in pd.unique(fold_ids):
        y_fold = y[fold_ids == f]
        per_fold.append(np.mean([average_precision_score(y_fold, rng.random(len(y_fold))) for _ in range(n_rankings)]))
    return float(np.mean(per_fold))


def shuffle_within_groups(y, groups, seed=SEED):
    groups = np.asarray(groups)
    rng = np.random.default_rng(seed)
    shuffled = y.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        shuffled[idx] = rng.permutation(y[idx])
    return shuffled


def git_state():
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"),
            "uncommitted_tracked_changes": run("status", "--porcelain", "--untracked-files=no").splitlines()}


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__}


def c_edge_warnings(c_counts, n_folds, share=0.25):
    """Warnings for models whose chosen C is at an edge of C_GRID in at least share of the folds."""
    warnings = []
    for name, counts in c_counts.items():
        low, high = counts[str(C_GRID[0])], counts[str(C_GRID[-1])]
        if (low + high) / n_folds >= share:
            warnings.append(f"{name}: C at an edge of the grid in {low} (lowest) + {high} (highest) of {n_folds} folds")
    return warnings


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=lambda v: v.item() if isinstance(v, np.generic) else str(v))
