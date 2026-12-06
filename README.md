# Deception detection in conversation (bachelor thesis code)

Code for my bachelor thesis on message-level deception detection in two conversational datasets,
Diplomacy and DECOUR. The question is whether conversational context helps beyond the single statement.
There are three tiers of models: single-statement baselines (TF-IDF + logistic regression), interpretable
conversational feature groups, and fine-tuned transformers with and without context.

## Data (not included)

Neither dataset is in this repository. Put both under `data/`, which git ignores.

- Diplomacy (Peskov et al., 2020): download from
  [github.com/DenisPeskoff/2020_acl_diplomacy](https://github.com/DenisPeskoff/2020_acl_diplomacy) (CC BY 4.0)
  and put `train.jsonl`, `validation.jsonl` and `test.jsonl` in `data/`.
- DECOUR (Fornaciari & Poesio, 2012): request it from the original authors. It may only be used anonymously
  and is not redistributed here. Put the XML hearings in `data/decour/DECOUR_2012_original/`.

## Setup

```
pip install -r requirements.txt
```

The transformer runs also need `torch`, `transformers==5.20.2`, `sentencepiece` and a GPU. I ran them on
Google Colab with `colab/exp05.ipynb`.

## Experiments

Run every script from the project root. Outputs go to `results/`, except for `run_transformer.py`, which
writes to the folder given on the command line.

| Experiment | What | Script |
|---|---|---|
| EXP-01b | Diplomacy baselines (majority, length only, TF-IDF + LR) | `baselines/diplomacy_tfidf_lr.py` |
| EXP-02 | DECOUR baselines | `baselines/decour_tfidf_lr.py` |
| EXP-03b | Feature groups (CTX, QST, LIS, POS, DEV) on top of the baseline | `experiments/run_groups.py` |
| EXP-05 | Fine-tuned transformers, target only vs target + context | `experiments/run_transformer.py` (via `colab/exp05.ipynb`), `analysis/exp05_shuffle_chance_range.py` |
| EXP-06 | DEV vs QST and LIS, paired per fold | `analysis/dev_vs_other_groups.py` |
| Descriptives | Lie rate per game, labels per subject, two figures | `analysis/descriptives.py` |

The baselines and `run_groups.py` only need the data. `run_transformer.py` and `dev_vs_other_groups.py`
read the output of `run_groups.py`, and `descriptives.py` reads the Diplomacy baseline summary.

Shared code: `loaders/` (dataset loaders), `pipeline/core.py` (nested CV, tuning, metrics, bootstrap) and
`features/groups.py` (feature groups).

## Results

`results/` only holds summary results: per-fold tables, position bins and thirds, and summary JSONs.
The out-of-fold files with one row per message or utterance (`*_oof*.csv`) are not published, but the scripts
above regenerate them from the data. The `_v2` / `_v2grid` suffix marks the final runs with the wider C grid.
