"""Conversational feature groups on top of the TF-IDF + LR baseline (features/groups.py).

Models: baseline plus one group (CTX context window, QST questions, LIS listener, POS position, DEV deviation
from the speaker's own earlier messages), ALL = all five, DEV_m5 / ALL_m5 with m = 5 as robustness, and the
exploratory CTX-sep / ALL-sep with the context in its own TF-IDF block. LIS uses the reply, so information
after the target message.
Diplomacy: leave-one-game-out (12 folds); DECOUR: leave-one-subject-out (31 folds).
Also per position bin and per third of the conversation / hearing.

Run from the project root:  python experiments/run_groups.py [diplomacy] [decour]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features.groups import (build_context, deviation_features, listener_features,  # noqa: E402
                             position_features, question_features)
from loaders import decour, diplomacy  # noqa: E402
from pipeline.core import (C_GRID, INNER_FOLDS, N_BOOTSTRAP, SEED, FeatureSpec, c_edge_warnings,  # noqa: E402
                           cluster_resamples, expected_random_pr_auc, git_state, grouped_outer_cv, model_input,
                           paired_per_fold_difference, save_json, tfidf_lr, versions)

RESULTS_DIR = ROOT / "results"
DECOUR_DIR = ROOT / "data" / "decour" / "DECOUR_2012_original"
SUFFIX = "_v2"
GROUPS = ["CTX", "QST", "LIS", "POS", "DEV"]
EXPLORATORY = ["CTX-sep", "ALL-sep"]
BIN_EDGES, BINS = [0, 5, 20, 50, np.inf], ["1-5", "6-20", "21-50", "51+"]
THIRDS = ["first", "middle", "last"]
MIN_POSITIVES = 2  # a fold is skipped in a bin / third with fewer positives than this, or without negatives
ID_COLUMNS = {"diplomacy": ["game_id", "conversation_id", "message_index"],
              "decour": ["hearing_id", "subject_id", "turn_index", "utt_index_in_turn", "utt_index_in_hearing",
                         "exchange_index", "questioner"]}
EXPECTED_SHARES = {  # (expected share, tolerance), from the data exploration
    "diplomacy": {"has_reply": (0.595, 0.001), "earlier_own_at_least_3": (0.919, 0.001),
                  "earlier_own_at_least_5": (0.873, 0.001)},
    "decour": {"earlier_own_at_least_3": (0.965, 0.001), "earlier_own_at_least_5": (0.942, 0.001),
               "question_turn_in_context": (1.0, 0.0)},
}


def load(dataset):
    """Target table with y, fold (outer CV group), position and unit (conversation / hearing), and for DECOUR
    the table of all turns (None for Diplomacy)."""
    if dataset == "diplomacy":
        df = diplomacy.load_diplomacy(ROOT / "data")
        diplomacy.check_expected_counts(df)
        return df.assign(y=df.lie, fold=df.game_id, position=df.message_index + 1, unit=df.conversation_id), None
    df, turns = decour.load_decour(DECOUR_DIR), decour.load_decour_turns(DECOUR_DIR)
    decour.check_expected_counts(df, turns)
    return df.assign(fold=df.subject_id, position=df.exchange_index, unit=df.hearing_id), turns


def spec(text_col, *groups, context_col=None):
    """FeatureSpec with the numeric and the text-valued (one-hot encoded) columns of the group tables."""
    columns = [(c, g[c].dtype == object) for g in groups for c in g]
    return FeatureSpec(text_col, tuple(c for c, cat in columns if not cat), tuple(c for c, cat in columns if cat),
                       context_col)


def thirds(df):
    """First / middle / last third of the unit by position; missing for units with fewer than 3 positions."""
    n = df.groupby("unit").position.transform("max")
    third = np.floor(3 * (df.position - 1) / n).astype(int).map(dict(enumerate(THIRDS)))
    return third.where(n >= 3)


def check(name, found, expected, tolerance):
    return {"check": name, "found": float(found), "expected": expected, "tolerance": tolerance,
            "passed": bool(abs(found - expected) <= tolerance)}


def stop_if_failed(checks):
    table = pd.DataFrame(checks)
    print(table.to_string(index=False))
    if not table.passed.all():
        raise SystemExit("check failed: " + ", ".join(table[~table.passed].check))


def data_checks(dataset, df, context):
    found = {"earlier_own_at_least_3": (df.few_history_m3 == 0).mean(),
             "earlier_own_at_least_5": (df.few_history_m5 == 0).mean()}
    if dataset == "diplomacy":
        found["has_reply"] = df.has_reply.mean()
    else:
        # an interviewee turn always follows an interviewer turn, so the turn before the target is its question
        found["question_turn_in_context"] = np.mean([turn - 1 in ids for turn, ids
                                                     in zip(df.turn_index, context.context_ids)])
    return [check(k, found[k], *EXPECTED_SHARES[dataset][k]) for k in EXPECTED_SHARES[dataset]]


def gain(values_a, values_b, folds):
    """Paired per-fold difference a - b with a 95% CI from bootstrapping the folds, and a verdict."""
    result = paired_per_fold_difference(values_a, values_b, folds, cluster_resamples(folds))
    low, high = result["ci95"]
    result["verdict"] = "helps" if low > 0 else "hurts" if high < 0 else "no clear answer"
    return result


def usable_folds(y, fold_ids, mask):
    return np.array([f for f in pd.unique(fold_ids)
                     if y[mask & (fold_ids == f)].sum() >= MIN_POSITIVES and (y[mask & (fold_ids == f)] == 0).any()])


def subset_table(df, scores, predictions, column, values):
    """Per value of column (position bin or third) and model: size, mean per-fold PR-AUC over the usable folds,
    gain vs the model called "baseline", pooled F1 and the PR-AUC of random scores on the same folds."""
    y, fold_ids, n_folds, rows = df.y.to_numpy(), df.fold.to_numpy(), df.fold.nunique(), []
    for value in values:
        mask = (df[column] == value).to_numpy()
        used = usable_folds(y, fold_ids, mask)
        in_fold = [mask & (fold_ids == f) for f in used]
        pr_auc = {m: np.array([average_precision_score(y[rows], s[rows]) for rows in in_fold])
                  for m, s in scores.items()}
        in_used = mask & np.isin(fold_ids, used)
        shared = {column: value, "n_rows": int(mask.sum()), "n_pos": int(y[mask].sum()), "base_rate": y[mask].mean(),
                  "n_folds_used": len(used), "n_folds_skipped": n_folds - len(used),
                  "random_pr_auc": expected_random_pr_auc(y[in_used], fold_ids[in_used])}
        for m in scores:
            row = {**shared, "model": m, "mean_per_fold_pr_auc": pr_auc[m].mean(),
                   "pooled_f1": f1_score(y[mask], predictions[m][mask], zero_division=0)}
            if m != "baseline":
                g = gain(pr_auc[m], pr_auc["baseline"], used)
                row.update(gain=g["mean"], ci_low=g["ci95"][0], ci_high=g["ci95"][1], n_ahead=g["n_folds_a_ahead"],
                           verdict=g["verdict"])
            rows.append(row)
    return pd.DataFrame(rows)


def run(dataset):
    start = time.perf_counter()
    git = git_state()
    df, turns = load(dataset)
    context = build_context(df, dataset, turns)
    qst, lis, pos = question_features(df, context, dataset), listener_features(df, dataset, turns), \
        position_features(df, dataset)
    dev3, dev5 = deviation_features(df, dataset, 3), deviation_features(df, dataset, 5)
    df = pd.concat([df, context[["text_ctx", "context_text"]], qst, lis, pos, dev3, dev5], axis=1)
    df["position_bin"] = pd.cut(df.position, BIN_EDGES, labels=BINS).astype(str)
    df["third"] = thirds(df)
    models = {"baseline": spec("text"), "CTX": spec("text_ctx"), "QST": spec("text", qst), "LIS": spec("text", lis),
              "POS": spec("text", pos), "DEV": spec("text", dev3), "ALL": spec("text_ctx", qst, lis, pos, dev3),
              "DEV_m5": spec("text", dev5), "ALL_m5": spec("text_ctx", qst, lis, pos, dev5),
              "CTX-sep": spec("text", context_col="context_text"),
              "ALL-sep": spec("text", qst, lis, pos, dev3, context_col="context_text")}
    checks = data_checks(dataset, df, context)
    stop_if_failed(checks)

    y, fold_ids = df.y.to_numpy(), df.fold.to_numpy()
    scores, predictions, per_fold, runtime = {}, {}, {}, {}
    for name, s in models.items():
        t0 = time.perf_counter()
        scores[name], predictions[name], per_fold[name] = grouped_outer_cv(lambda C, s=s: tfidf_lr(C, s),
                                                                           model_input(df, s), y, fold_ids)
        runtime[name] = time.perf_counter() - t0
        print(f"{dataset} {name:<8} mean per-fold PR-AUC {per_fold[name].pr_auc.mean():.3f} "
              f"({runtime[name]:.0f} s)", flush=True)
    fold_columns = ["group", "n", "n_pos"]
    same_rows_folds = all(f[fold_columns].equals(per_fold["baseline"][fold_columns]) for f in per_fold.values())
    checks.append(check("same_rows_and_folds_for_every_model", float(same_rows_folds), 1.0, 0.0))
    stop_if_failed(checks)

    folds = per_fold["baseline"].group.to_numpy()

    def minus(a, b):
        return gain(per_fold[a].pr_auc.to_numpy(), per_fold[b].pr_auc.to_numpy(), folds)

    results = {}
    for name in models:
        f = per_fold[name]
        results[name] = {
            **({"label": "EXPLORATORY (post hoc)"} if name in EXPLORATORY else {}),
            "features": {"text": models[name].text_col, "context": models[name].context_col,
                         "numeric": list(models[name].numeric), "categorical": list(models[name].categorical)},
            "mean_per_fold_pr_auc": float(f.pr_auc.mean()), "sd_per_fold_pr_auc": float(f.pr_auc.std()),
            "pooled_pr_auc": float(average_precision_score(y, scores[name])),
            "pooled_f1": float(f1_score(y, predictions[name], zero_division=0)),
            "C_counts": {str(c): int((f.C == c).sum()) for c in C_GRID}, "runtime_s": runtime[name],
        }
        if name != "baseline":
            results[name]["vs_baseline"] = minus(name, "baseline")
            g = results[name]["vs_baseline"]
            print(f"{name} - baseline: {g['mean']:+.3f} [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}] {g['verdict']}")
    best = max(GROUPS, key=lambda g: results[g]["vs_baseline"]["mean"])
    all_vs_best = {"label": "EXPLORATORY", "best_group": best, "all_minus_best": minus("ALL", best),
                   "all_sep_minus_best": minus("ALL-sep", best)}
    ctx_sep_vs_ctx = {"label": "EXPLORATORY (post hoc)", "ctx_sep_minus_ctx": minus("CTX-sep", "CTX")}

    bins = subset_table(df, scores, predictions, "position_bin", BINS)
    in_thirds = df.third.notna().to_numpy()
    third_table = subset_table(df[in_thirds], {m: s[in_thirds] for m, s in scores.items()},
                               {m: p[in_thirds] for m, p in predictions.items()}, "third", THIRDS)
    no_skill = expected_random_pr_auc(y, fold_ids)

    warnings = c_edge_warnings({name: r["C_counts"] for name, r in results.items()}, len(folds))
    for w in warnings:
        print("WARNING:", w)

    feature_columns = list(dict.fromkeys(c for s in models.values() for c in s.numeric))
    summary = {
        "experiment": "EXP-03b feature groups (tier 2)", "dataset": dataset, "git": git,
        "settings": {"seed": SEED, "C_grid": C_GRID, "outer_cv": "leave-one-group-out by " +
                     ("game (12 folds)" if dataset == "diplomacy" else "subject (31 folds)"),
                     "inner_cv": f"GroupKFold({INNER_FOLDS}) by the same group, C by average precision",
                     "threshold": "max positive-class F1 on inner out-of-fold scores",
                     "tfidf_lr": str(tfidf_lr(1.0).get_params()["steps"]),
                     "bootstrap": f"{N_BOOTSTRAP} resamples of folds (seed {SEED}), percentile 95% CI",
                     "bins": "position 1-5, 6-20, 21-50, >= 51",
                     "position": "message position in the conversation" if dataset == "diplomacy"
                                 else "exchange_index",
                     "bin_fold_skip_rule": f"fewer than {MIN_POSITIVES} positives or no negatives"},
        "versions": versions(),
        "data": {"n_rows": len(df), "n_pos": int(y.sum()), "base_rate": float(y.mean()),
                 "n_folds": len(folds), "n_units": int(df.unit.nunique()),
                 "n_units_left_out_of_thirds": int(df[~in_thirds].unit.nunique()),
                 "n_rows_left_out_of_thirds": int((~in_thirds).sum())},
        "checks": checks,
        "feature_means": df[feature_columns].mean().to_dict(),
        **({"questioner_role_counts": df.questioner_role.value_counts().to_dict()} if dataset == "decour" else {}),
        "models": results,
        "best_group_vs_all": all_vs_best,
        "ctx_sep_vs_ctx": ctx_sep_vs_ctx,
        "no_skill_mean_per_fold_pr_auc_random_scores": no_skill,
        "notes": ["LIS uses the reply, i.e. information after the target message: not usable for real-time "
                  "detection."],
        "warnings": warnings, "runtime_s": time.perf_counter() - start,
    }
    oof = df[ID_COLUMNS[dataset] + ["fold", "y", "position", "position_bin", "third"]].copy()
    for name in models:
        oof[f"score_{name}"], oof[f"pred_{name}"] = scores[name], predictions[name]
    prefix = RESULTS_DIR / f"groups_{dataset}"
    oof.to_csv(f"{prefix}_oof{SUFFIX}.csv", index=False)
    pd.concat([f.assign(model=m) for m, f in per_fold.items()]).to_csv(f"{prefix}_per_fold{SUFFIX}.csv", index=False)
    bins.to_csv(f"{prefix}_bins{SUFFIX}.csv", index=False)
    third_table.to_csv(f"{prefix}_thirds{SUFFIX}.csv", index=False)
    save_json(f"{prefix}_summary{SUFFIX}.json", summary)
    print(f"{dataset} done in {summary['runtime_s'] / 60:.0f} min")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["diplomacy", "decour"]:
        run(name)
