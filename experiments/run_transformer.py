"""Fine-tuned transformers with and without context. Needs a GPU (run on Google Colab, colab/exp05.ipynb).

    python experiments/run_transformer.py test OUT_DIR           one fold per dataset, 1 epoch, label-shuffle check
    python experiments/run_transformer.py full OUT_DIR           all folds, 3 epochs
    python experiments/run_transformer.py seeds OUT_DIR DATASET  full run again with training seeds 43 and 44

Models: microsoft/deberta-v3-base (Diplomacy), dbmdz/bert-base-italian-cased (DECOUR).
noctx = target text only; ctx = (target, context) with the context of CTX-sep in features/groups.py. The target is
never truncated; the oldest context tokens are dropped to fit MAX_LENGTH. Folds and rows are the same as in
experiments/run_groups.py (read from results/groups_<dataset>_oof_v2.csv). About 15% of the training groups are
held out to choose the threshold. Finished folds are saved in OUT_DIR, so a restarted run skips them.
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          get_linear_schedule_with_warmup, set_seed)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_groups import (BINS, ID_COLUMNS, RESULTS_DIR, THIRDS, check, gain, load,  # noqa: E402
                                    stop_if_failed, subset_table)
from features.groups import build_context  # noqa: E402
from pipeline.core import N_BOOTSTRAP, SEED, best_threshold, expected_random_pr_auc, git_state  # noqa: E402

MODELS = {"diplomacy": "microsoft/deberta-v3-base", "decour": "dbmdz/bert-base-italian-cased"}
CONDITIONS = ["noctx", "ctx"]
EPOCHS = {"test": 1, "full": 3}
MAX_LENGTH, BATCH_SIZE, EVAL_BATCH_SIZE = 256, 16, 64
LEARNING_RATE, WEIGHT_DECAY, WARMUP_SHARE, MAX_GRAD_NORM = 2e-5, 0.01, 0.1, 1.0
VAL_SHARE = 0.15
ROBUSTNESS_SEEDS = [43, 44]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FP16 = DEVICE.type == "cuda"
GPU = torch.cuda.get_device_name(0) if FP16 else "cpu"
transformers.logging.set_verbosity_error()  # hides the per-fold weight-loading report


def encode(tok, targets, contexts):
    """Model input per row and whether context tokens were dropped. Input = (target, context) with the oldest context
    tokens dropped to fit MAX_LENGTH (tok has truncation_side="left"), or the target alone if the context is empty
    or the target leaves no room for it. The target is never cut."""
    n_target = [len(ids) for ids in tok(list(targets), add_special_tokens=False)["input_ids"]]
    n_context = [len(ids) for ids in tok(list(contexts), add_special_tokens=False)["input_ids"]]
    room = MAX_LENGTH - tok.num_special_tokens_to_add(pair=True)
    rows = [dict(tok(t, c, truncation="only_second", max_length=MAX_LENGTH) if c and nt < room else tok(t))
            for t, c, nt in zip(targets, contexts, n_target)]
    return rows, np.array([nc > 0 and nt + nc > room for nt, nc in zip(n_target, n_context)])


def truncation_examples_hold(tok):
    """True if encode gives the hand-built inputs for 3 constructed examples: short target + short context (nothing
    cut), short target + long context (only the oldest context tokens cut), long target + context (target alone)."""
    short, long_text = "uno due tre", " ".join(str(i) for i in range(400))
    s, l = (tok(text, add_special_tokens=False)["input_ids"] for text in (short, long_text))
    cls, sep, k = [tok.cls_token_id], [tok.sep_token_id], MAX_LENGTH - len(s) - 3
    rows, _ = encode(tok, [short, short, long_text], [short, long_text, short])
    return len(l) > MAX_LENGTH and [r["input_ids"] for r in rows] == [cls + s + sep + s + sep,
                                                                      cls + s + sep + l[-k:] + sep, cls + l + sep]


def tier2_table(dataset, df):
    """The EXP-03b out-of-fold table and whether it has exactly the same rows, labels and folds in the same order."""
    keys = ID_COLUMNS[dataset] + ["fold", "y"]
    tier2 = pd.read_csv(RESULTS_DIR / f"groups_{dataset}_oof_v2.csv", dtype={c: str for c in keys})
    return tier2, tier2[keys].equals(df[keys].astype(str).reset_index(drop=True))


def train(model_name, data, epochs, collate, seed):
    """Fine-tune the pretrained model on data (rows with labels), class-weighted cross-entropy, linear warmup/decay."""
    set_seed(seed)
    # fp32 weights (the DeBERTa-v3 checkpoint is stored in fp16); fp16 only inside autocast
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2,
                                                               dtype=torch.float32).to(DEVICE)
    y = np.array([d["labels"] for d in data])
    weight = torch.tensor(compute_class_weight("balanced", classes=np.array([0, 1]), y=y), dtype=torch.float32,
                          device=DEVICE)
    loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps = epochs * len(loader)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_SHARE * steps), steps)
    scaler = torch.amp.GradScaler(enabled=FP16)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(DEVICE)
            labels = batch.pop("labels")
            with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=FP16):
                logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), labels, weight=weight)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
    return model


@torch.no_grad()
def predict(model, data, collate):
    """Positive-class probability for every row of data."""
    model.eval()
    probs = []
    for i in range(0, len(data), EVAL_BATCH_SIZE):
        with torch.autocast(DEVICE.type, dtype=torch.float16, enabled=FP16):
            logits = model(**collate(data[i:i + EVAL_BATCH_SIZE]).to(DEVICE)).logits
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
    return torch.cat(probs).numpy()


def fold_result(path, model_name, rows, y, groups, test_group, epochs, collate, seed):
    """Scores of one outer fold: train (training seed seed) on the training groups minus ~15% validation groups, choose
    the F1 threshold on validation, score the test group. Read from path if this fold already ran, else written there."""
    if path.exists():
        return json.loads(path.read_text())
    start = time.perf_counter()
    train_idx, test_idx = np.flatnonzero(groups != test_group), np.flatnonzero(groups == test_group)
    split = GroupShuffleSplit(n_splits=1, test_size=VAL_SHARE, random_state=SEED)
    fit, val = (train_idx[i] for i in next(split.split(train_idx, groups=groups[train_idx])))
    assert y[val].sum() > 0, f"fold {test_group}: no positives in the validation groups"
    model = train(model_name, [{**rows[i], "labels": int(y[i])} for i in fit], epochs, collate, seed)
    threshold = best_threshold(y[val], predict(model, [rows[i] for i in val], collate))
    result = {"group": str(test_group), "test_rows": test_idx.tolist(),
              "scores": predict(model, [rows[i] for i in test_idx], collate).tolist(), "threshold": threshold,
              "val_groups": " ".join(map(str, np.unique(groups[val]))), "n_fit": len(fit), "n_val": len(val),
              "epochs": epochs, "gpu": GPU, "minutes": (time.perf_counter() - start) / 60}
    path.with_suffix(".tmp").write_text(json.dumps(result))
    path.with_suffix(".tmp").replace(path)
    return result


def fold_row(result, y):
    """Per-fold metrics of a fold result against the labels y."""
    idx, scores = np.array(result["test_rows"]), np.array(result["scores"])
    pred = scores >= result["threshold"]
    return {"group": result["group"], "n": len(idx), "n_pos": int(y[idx].sum()), "base_rate": y[idx].mean(),
            "f1": f1_score(y[idx], pred, zero_division=0), "pr_auc": average_precision_score(y[idx], scores),
            "share_pred_pos": pred.mean(), **{k: result[k] for k in ["threshold", "val_groups", "n_fit", "n_val",
                                                                     "epochs", "gpu", "minutes"]}}


def per_fold_pr_auc(y, scores, fold_ids):
    return np.array([average_precision_score(y[fold_ids == f], scores[fold_ids == f]) for f in np.unique(fold_ids)])


def metrics(y, scores, pred, fold_ids):
    """Table A: mean per-fold PR-AUC, pooled PR-AUC and pooled threshold metrics (positive class = 1)."""
    return {"mean_per_fold_pr_auc": per_fold_pr_auc(y, scores, fold_ids).mean(),
            "pooled_pr_auc": average_precision_score(y, scores), "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "accuracy": accuracy_score(y, pred), "balanced_accuracy": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"), "roc_auc": roc_auc_score(y, scores)}


def analyse(dataset, tier2, y, results, checks):
    """Tables A-C from the out-of-fold scores; returns oof, per-fold, bins and thirds tables and the summary parts."""
    fold_ids = tier2.fold.to_numpy()
    frame = tier2.assign(y=y)
    scores = {"tfidf_baseline": tier2.score_baseline.to_numpy(), "ctx_sep": tier2["score_CTX-sep"].to_numpy()}
    preds = {"tfidf_baseline": tier2.pred_baseline.to_numpy(), "ctx_sep": tier2["pred_CTX-sep"].to_numpy()}
    for c in CONDITIONS:
        scores[c], threshold = np.full(len(y), np.nan), np.full(len(y), np.nan)
        for r in results[c]:
            scores[c][r["test_rows"]], threshold[r["test_rows"]] = r["scores"], r["threshold"]
        preds[c] = (scores[c] >= threshold).astype(int)
    checks.append(check("every_row_scored_once_per_condition", float(all(
        sorted(i for r in results[c] for i in r["test_rows"]) == list(range(len(y))) for c in CONDITIONS)), 1.0, 0.0))
    reference = pd.read_csv(RESULTS_DIR / f"groups_{dataset}_per_fold_v2.csv", dtype={"group": str})
    for name, tier2_name in [("tfidf_baseline", "baseline"), ("ctx_sep", "CTX-sep")]:
        ref = reference[reference.model == tier2_name].set_index("group").pr_auc.reindex(np.unique(fold_ids))
        checks.append(check(f"{name}_per_fold_pr_auc_equals_exp03b_file", np.abs(
            per_fold_pr_auc(y, scores[name], fold_ids) - ref.to_numpy()).max(), 0.0, 1e-9))
    stop_if_failed(checks)

    folds = np.unique(fold_ids)
    pf = {m: per_fold_pr_auc(y, s, fold_ids) for m, s in scores.items()}
    table_a = {m: metrics(y, scores[m], preds[m], fold_ids) for m in scores}
    table_b = {"ctx_minus_noctx (MAIN)": gain(pf["ctx"], pf["noctx"], folds),
               "noctx_minus_tfidf_baseline": gain(pf["noctx"], pf["tfidf_baseline"], folds),
               "ctx_minus_ctx_sep (EXPLORATORY)": gain(pf["ctx"], pf["ctx_sep"], folds)}
    # subset_table compares every model with the one called "baseline": here noctx
    pair_scores, pair_preds = {"baseline": scores["noctx"], "ctx": scores["ctx"]}, \
        {"baseline": preds["noctx"], "ctx": preds["ctx"]}
    bins = subset_table(frame, pair_scores, pair_preds, "position_bin", BINS)
    in_thirds = frame.third.notna().to_numpy()
    thirds = subset_table(frame[in_thirds], {m: s[in_thirds] for m, s in pair_scores.items()},
                          {m: p[in_thirds] for m, p in pair_preds.items()}, "third", THIRDS)
    oof = frame[ID_COLUMNS[dataset] + ["fold", "y", "position", "position_bin", "third"]]
    for c in CONDITIONS:
        oof = oof.assign(**{f"score_{c}": scores[c], f"pred_{c}": preds[c]})
    per_fold = pd.concat([pd.DataFrame([fold_row(r, y) for r in results[c]]).assign(model=c) for c in CONDITIONS])
    return oof, per_fold, *(t.replace({"model": {"baseline": "noctx"}}) for t in (bins, thirds)), \
        {"table_a": table_a, "table_b": table_b, "no_skill_mean_per_fold_pr_auc_random_scores":
         expected_random_pr_auc(y, fold_ids)}


def run(dataset, mode, out, seed=SEED):
    """Train or read every fold of the mode; the full mode then writes the result files (named _seed<seed> for a
    robustness seed)."""
    start, git = time.perf_counter(), git_state()
    tag = "" if seed == SEED else f"_seed{seed}"
    paths = {kind: out / f"transformer_{dataset}{tag}_{kind}.{'json' if kind == 'summary' else 'csv'}"
             for kind in ["oof", "per_fold", "bins", "thirds", "summary"]}
    if mode == "full" and any(p.exists() for p in paths.values()):
        raise SystemExit(f"results for {dataset}{tag} already exist in {out}; not overwriting")
    print(f"\n######## {dataset} | {mode} | training seed {seed} | {GPU} | fp16 {FP16} ########", flush=True)
    df, turns = load(dataset)
    context = build_context(df, dataset, turns).context_text
    tier2, same_rows = tier2_table(dataset, df)
    tok = AutoTokenizer.from_pretrained(MODELS[dataset], truncation_side="left")
    rows = {"noctx": encode(tok, df.text, [""] * len(df))[0]}
    rows["ctx"], cut = encode(tok, df.text, context)
    lengths = {c: np.array([len(r["input_ids"]) for r in rows[c]]) for c in CONDITIONS}
    truncation = {"pct_rows_context_truncated": 100 * cut.mean(),
                  "pct_rows_target_alone_over_max_length": 100 * (lengths["noctx"] > MAX_LENGTH).mean(),
                  "n_rows_empty_context": int((context == "").sum()),
                  **{f"max_input_tokens_{c}": int(lengths[c].max()) for c in CONDITIONS},
                  **{f"mean_input_tokens_{c}": lengths[c].mean() for c in CONDITIONS}}
    checks = [check("same_rows_labels_folds_as_exp03b", float(same_rows), 1.0, 0.0),
              check("truncation_examples_target_whole_oldest_context_dropped", float(truncation_examples_hold(tok)),
                    1.0, 0.0),
              check("max_input_tokens_within_512_positions_of_both_models",
                    float(max(lengths["ctx"].max(), lengths["noctx"].max()) <= 512), 1.0, 0.0)]
    stop_if_failed(checks)
    print(json.dumps(truncation, indent=1))

    y, groups = df.y.to_numpy(), df.fold.to_numpy()
    folds = np.unique(groups)[:1] if mode == "test" else np.unique(groups)
    collate = DataCollatorWithPadding(tok)
    out.mkdir(parents=True, exist_ok=True)
    results = {c: [] for c in CONDITIONS}
    for c in CONDITIONS:
        for g in folds:
            r = fold_result(out / f"{dataset}{tag}_{c}_{g}.json", MODELS[dataset], rows[c], y, groups, g,
                            EPOCHS[mode], collate, seed)
            results[c].append(r)
            row = fold_row(r, y)
            print(f"{dataset} {c:<5} fold {g}: n {row['n']} | PR-AUC {row['pr_auc']:.3f} (base rate "
                  f"{row['base_rate']:.3f}) | F1 {row['f1']:.3f} | predicted positive {row['share_pred_pos']:.3f} | "
                  f"{r['minutes']:.1f} min on {r['gpu']}", flush=True)
    if mode == "test":
        report = {"truncation": truncation, "checks": checks,
                  "folds": [{**fold_row(r, y), "model": c} for c in CONDITIONS for r in results[c]]}
        if dataset == "decour":
            r = fold_result(out / f"{dataset}_noctx_{folds[0]}_labels_permuted_across_rows.json", MODELS[dataset],
                            rows["noctx"], np.random.default_rng(SEED).permutation(y), groups, folds[0], EPOCHS[mode],
                            collate, seed)
            test = groups == folds[0]
            report["label_shuffle"] = {**fold_row(r, y), "random_scores_pr_auc": expected_random_pr_auc(
                y[test], groups[test])}
            print("label shuffle:", json.dumps(report["label_shuffle"], default=str))
        (out / f"test_{dataset}.json").write_text(json.dumps(report, indent=1, default=str))
        return

    oof, per_fold, bins, thirds, analyses = analyse(dataset, tier2, y, results, checks)
    warnings = [f"{m} fold {r['group']}: predictions all one class" for m, f in per_fold.groupby("model")
                for _, r in f.iterrows() if r.share_pred_pos in (0, 1)]
    summary = {
        "experiment": "EXP-05 fine-tuned transformers (tier 3)", "dataset": dataset, "git": git,
        "settings": {"model": MODELS[dataset], "conditions": "noctx = target only; ctx = (target, CTX-sep context)",
                     "max_length": MAX_LENGTH, "truncation": "target never cut; context cut from its oldest end",
                     "epochs": EPOCHS[mode], "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
                     "weight_decay": WEIGHT_DECAY, "warmup_share": WARMUP_SHARE, "max_grad_norm": MAX_GRAD_NORM,
                     "loss": "cross-entropy with balanced class weights of the training part", "fp16": FP16,
                     "training_seed": seed, "validation": f"GroupShuffleSplit(test_size={VAL_SHARE}, seed {SEED}) of the "
                     "training groups, used only to choose the threshold maximising positive-class F1",
                     "bootstrap": f"{N_BOOTSTRAP} resamples of folds (seed {SEED}), percentile 95% CI"},
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "scikit-learn": sklearn.__version__, "gpu": GPU},
        "data": {"n_rows": len(y), "n_pos": int(y.sum()), "base_rate": y.mean(), "n_folds": len(folds)},
        "checks": checks, "truncation": truncation, **analyses, "warnings": warnings,
        "minutes_per_fold": per_fold.groupby("model").minutes.mean().to_dict(),
        "runtime_minutes_this_session": (time.perf_counter() - start) / 60,
    }
    for kind, table in [("oof", oof), ("per_fold", per_fold), ("bins", bins), ("thirds", thirds)]:
        table.to_csv(paths[kind], index=False)
    paths["summary"].write_text(json.dumps(summary, indent=2, default=lambda v: v.item() if isinstance(
        v, np.generic) else str(v)), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["table_a", "table_b", "warnings"]}, indent=1, default=str))
    print(f"wrote {', '.join(p.name for p in paths.values())}")


def seed_table(dataset, out):
    """Per training seed, and for the per-fold PR-AUC averaged over the seeds: ctx - noctx (main), noctx - TF-IDF and
    ctx - CTX-sep (per-fold PR-AUC; TF-IDF and CTX-sep from EXP-03b), plus the SD of each mean over the seeds. Seed 42
    comes from results/, the robustness seeds from out."""
    files = {SEED: RESULTS_DIR / f"transformer_{dataset}_per_fold.csv",
             **{s: out / f"transformer_{dataset}_seed{s}_per_fold.csv" for s in ROBUSTNESS_SEEDS}}
    pr_auc = {s: pd.read_csv(f, dtype={"group": str}).pivot(index="group", columns="model", values="pr_auc")
              for s, f in files.items()}
    pr_auc["mean over seeds"] = sum(pr_auc.values()) / len(files)
    tier2 = pd.read_csv(RESULTS_DIR / f"groups_{dataset}_per_fold_v2.csv", dtype={"group": str}).pivot(
        index="group", columns="model", values="pr_auc").rename(columns={"baseline": "tfidf", "CTX-sep": "ctx_sep"})
    folds = pr_auc[SEED].index.to_numpy()
    rows = []
    for seed, t in pr_auc.items():
        t = t.join(tier2[["tfidf", "ctx_sep"]])
        for a, b in [("ctx", "noctx"), ("noctx", "tfidf"), ("ctx", "ctx_sep")]:
            g = gain(t[a].to_numpy(), t[b].to_numpy(), folds)
            rows.append({"seed": seed, "comparison": f"{a} - {b}", "mean_a": t[a].mean(), "mean_b": t[b].mean(),
                         "difference": g["mean"], "ci_low": g["ci95"][0], "ci_high": g["ci95"][1],
                         "n_a_ahead": g["n_folds_a_ahead"], "n_folds": g["n_folds"], "verdict": g["verdict"]})
    table = pd.DataFrame(rows)
    sd = table[table.seed.isin(files)].groupby("comparison", sort=False)[["mean_a", "mean_b", "difference"]].std()
    table = pd.concat([table, sd.reset_index().assign(seed="sd over seeds")], ignore_index=True)
    path = out / f"transformer_{dataset}_seeds.csv"
    if path.exists():
        raise SystemExit(f"{path} already exists; not overwriting")
    table.to_csv(path, index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {path.name}")


if __name__ == "__main__":
    mode, out_dir = sys.argv[1], Path(sys.argv[2])
    assert mode in ["test", "full", "seeds"], "mode is test, full or seeds"
    if mode == "seeds":
        dataset = sys.argv[3]
        for s in ROBUSTNESS_SEEDS:
            if not (out_dir / f"transformer_{dataset}_seed{s}_summary.json").exists():  # else finished before a restart
                run(dataset, "full", out_dir, s)
        seed_table(dataset, out_dir)
    else:
        for name in MODELS:
            run(name, mode, out_dir)
