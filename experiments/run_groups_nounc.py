"""EXP-07: the DECOUR feature-group models of EXP-03b (experiments/run_groups.py) without the "uncertain"
utterances, so false (1) vs true (0). Features are built on all utterances, then the uncertain rows are dropped.
Run from the project root:  python experiments/run_groups_nounc.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_groups import ID_COLUMNS, RESULTS_DIR, check, gain, load, spec, stop_if_failed  # noqa: E402
from features.groups import (build_context, deviation_features, listener_features,  # noqa: E402
                             position_features, question_features)
from pipeline.core import (C_GRID, INNER_FOLDS, N_BOOTSTRAP, SEED, c_edge_warnings,  # noqa: E402
                           expected_random_pr_auc, git_state, grouped_outer_cv, model_input, save_json, tfidf_lr,
                           versions)

MAIN_RUN = RESULTS_DIR / "groups_decour_summary_v2.json"
BASELINE_RUN = RESULTS_DIR / "decour_baseline_summary_v2.json"
EXPECTED = {"n_rows": 2147, "n_false": 945, "n_true": 1202, "n_subjects": 31, "subjects_with_both_classes": 31}


def features():
    """Target table with the EXP-03b feature groups (DEV with m = 3), built on all utterances."""
    df, turns = load("decour")
    context = build_context(df, "decour", turns)
    groups = {"QST": question_features(df, context, "decour"), "LIS": listener_features(df, "decour", turns),
              "POS": position_features(df, "decour"), "DEV": deviation_features(df, "decour", 3)}
    return pd.concat([df, context[["text_ctx"]], *groups.values()], axis=1), groups


def same_features_as_main_run(df, groups):
    main = json.loads(MAIN_RUN.read_text())
    checks = [check(f"mean_{c}_as_main_run", df[c].mean(), main["feature_means"][c], 1e-12)
              for g in groups.values() for c in g if c in main["feature_means"]]
    same_roles = df.questioner_role.value_counts().to_dict() == main["questioner_role_counts"]
    return checks + [check("questioner_role_counts_as_main_run", float(same_roles), 1.0, 0.0)]


def filter_checks(df):
    both = df.groupby("fold").y.agg(lambda y: y.min() == 0 and y.max() == 1)
    found = {"n_rows": len(df), "n_false": df.y.sum(), "n_true": (df.y == 0).sum(),
             "n_subjects": df.fold.nunique(), "subjects_with_both_classes": both.sum()}
    return [check(k, found[k], v, 0) for k, v in EXPECTED.items()]


def main():
    start, git = time.perf_counter(), git_state()
    df, groups = features()
    checks = same_features_as_main_run(df, groups)
    df = df[df.label != "uncertain"].reset_index(drop=True)
    checks += filter_checks(df)
    stop_if_failed(checks)

    qst, lis, pos, dev = groups.values()
    models = {"baseline": spec("text"), "CTX": spec("text_ctx"), "QST": spec("text", qst), "LIS": spec("text", lis),
              "POS": spec("text", pos), "DEV": spec("text", dev), "ALL": spec("text_ctx", qst, lis, pos, dev)}
    y, fold_ids = df.y.to_numpy(), df.fold.to_numpy()
    scores, predictions, per_fold, runtime = {}, {}, {}, {}
    for name, s in models.items():
        t0 = time.perf_counter()
        scores[name], predictions[name], per_fold[name] = grouped_outer_cv(lambda C, s=s: tfidf_lr(C, s),
                                                                           model_input(df, s), y, fold_ids)
        runtime[name] = time.perf_counter() - t0
        f = per_fold[name]
        print(f"{name:<8} mean per-fold PR-AUC {f.pr_auc.mean():.3f} ({runtime[name]:.0f} s)", flush=True)
        scored_once = f.n.sum() == len(df) and f.group.is_unique and len(f) == EXPECTED["n_subjects"]
        new = [check(f"{name}_every_row_scored_once", float(scored_once), 1.0, 0.0)]
        if name == "baseline":
            expected = json.loads(BASELINE_RUN.read_text())["robustness_no_uncertain"]["mean_per_fold_pr_auc"]
            new.append(check("baseline_as_robustness_no_uncertain", f.pr_auc.mean(), expected, 1e-9))
        stop_if_failed(new)
        checks += new

    folds = per_fold["baseline"].group.to_numpy()
    pr_auc = {m: f.pr_auc.to_numpy() for m, f in per_fold.items()}
    results = {}
    for name, f in per_fold.items():
        results[name] = {"mean_per_fold_pr_auc": f.pr_auc.mean(), "sd_per_fold_pr_auc": f.pr_auc.std(),
                         "pooled_pr_auc": average_precision_score(y, scores[name]),
                         "pooled_false_f1": f1_score(y, predictions[name], zero_division=0),
                         "C_counts": {str(c): int((f.C == c).sum()) for c in C_GRID}, "runtime_s": runtime[name]}
        if name != "baseline":
            results[name]["vs_baseline"] = gain(pr_auc[name], pr_auc["baseline"], folds)
    dev_vs = {f"DEV_minus_{b}": gain(pr_auc["DEV"], pr_auc[b], folds) for b in ["QST", "LIS"]}
    warnings = c_edge_warnings({m: r["C_counts"] for m, r in results.items()}, len(folds))
    for w in warnings:
        print("WARNING:", w)

    summary = {
        "experiment": "EXP-07 feature groups without uncertain (DECOUR)", "git": git,
        "settings": {"target": "false (1) vs true (0); features built on all 3,015 utterances, uncertain rows "
                               "dropped afterwards (they stay in the context and the speaker history)",
                     "seed": SEED, "C_grid": C_GRID, "outer_cv": "leave-one-subject-out (31 folds)",
                     "inner_cv": f"GroupKFold({INNER_FOLDS}) by subject, C by average precision",
                     "threshold": "max false-class F1 on inner out-of-fold scores",
                     "bootstrap": f"{N_BOOTSTRAP} resamples of subjects (seed {SEED}), percentile 95% CI",
                     "verdict": "helps / hurts = CI fully above / below 0 (first model better / worse)"},
        "versions": versions(),
        "data": {"n_rows": len(df), "n_false": int(y.sum()), "n_true": int((y == 0).sum()),
                 "pooled_base_rate": y.mean(), "mean_per_fold_base_rate": per_fold["baseline"].base_rate.mean(),
                 "n_folds": len(folds), "folds_dropped": []},
        "checks": checks,
        "models": results,
        "dev_vs_other_groups": dev_vs,
        "no_skill_mean_per_fold_pr_auc_random_scores": expected_random_pr_auc(y, fold_ids),
        "notes": ["LIS uses the reply, i.e. information after the target message: not usable for real-time "
                  "detection."],
        "warnings": warnings, "runtime_s": time.perf_counter() - start,
    }
    oof = df[ID_COLUMNS["decour"] + ["fold", "y"]].copy()
    for name in models:
        oof[f"score_{name}"], oof[f"pred_{name}"] = scores[name], predictions[name]
    prefix = RESULTS_DIR / "groups_decour_nounc"
    oof.to_csv(f"{prefix}_oof.csv", index=False)
    pd.concat([f.assign(model=m) for m, f in per_fold.items()]).to_csv(f"{prefix}_per_fold.csv", index=False)
    save_json(f"{prefix}_summary.json", summary)
    print(f"done in {summary['runtime_s'] / 60:.0f} min")


if __name__ == "__main__":
    main()
