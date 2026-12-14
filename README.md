# Conversational context in automated deception detection

Code and summary results for my bachelor thesis. The thesis asks whether information from the conversation
helps to detect lies beyond the statement itself. It uses two datasets: Diplomacy (messages between players
of an online board game, labelled by the sender) and DECOUR (Italian court hearings, utterances labelled
against the court's judgment). It compares three types of models: simple baselines (majority, length and a
single-statement TF-IDF + logistic regression model), an interpretable model that adds one kind of
conversational information at a time to the single-statement model, and fine-tuned transformers
(DeBERTa-v3-base for Diplomacy, Italian BERT for DECOUR) on the target statement alone and with earlier turns.

## Data

Neither dataset is in this repository. Put both under `data/`, which git ignores.

- Diplomacy (Peskov et al., 2020): download it from
  [github.com/DenisPeskoff/2020_acl_diplomacy](https://github.com/DenisPeskoff/2020_acl_diplomacy)
  (CC BY 4.0). Put `train.jsonl`, `validation.jsonl` and `test.jsonl` in `data/`.
- DECOUR (Fornaciari & Poesio, 2012): request it from the original authors. It may only be used in anonymous
  form and is not redistributed here. Put the XML files of the hearings in `data/decour/DECOUR_2012_original/`.

## Setup

Local (everything except the transformers): Python 3.10.9.

```
python -m venv .venv
.venv\Scripts\activate        (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Run every script from the project root, for example `python experiments/run_groups.py`. Scripts write to
`results/` and overwrite their own earlier output there. `experiments/run_transformer.py` writes to the
folder given on the command line instead.

Transformers: Google Colab with a Tesla T4 GPU (Python 3.13.16, torch 2.14.1, transformers 5.20.2,
sentencepiece). The notebooks in `colab/` install transformers and sentencepiece; torch comes with Colab.
How to run them:

1. Run `experiments/run_groups.py` locally first. The transformer runner reads its out-of-fold files
   (`results/groups_<dataset>_oof_v2.csv`) to use the same folds and rows and to compare with the
   single-statement model.
2. Make a git bundle of the repository (`git bundle create bep_code.bundle HEAD`) and a zip `bep_data.zip`
   with `data/` and the two `results/groups_*_oof_v2.csv` files, keeping their folders.
3. Upload both to a private Google Drive folder and set `DRIVE` in the first cell of the notebook to it.
4. Choose a T4 GPU runtime and run the cells from top to bottom. Each finished fold is saved in the output
   folder on Drive, so after a disconnect you run the setup cells again and the run continues where it stopped.
   The runner does not overwrite finished result files.
5. Copy the result files from the output folder on Drive to `results/`.

`colab/exp05.ipynb` runs the modes `test`, `full` and `seeds decour` (learning rate 2e-5, 3 passes).
`colab/exp05b.ipynb` runs the final Diplomacy settings: `v2` (with a game number: a pilot on that game only)
and `v2-seeds` (learning rate 1e-5, best of up to 4 passes, retraining of failed runs). The modes are
described at the top of `experiments/run_transformer.py`.

## Where to find each part of the thesis

All result files are in `results/`.

| Thesis | Script | Result files |
|---|---|---|
| Figure 1: the two pipelines | `analysis/thesis_figures.py` (a drawing, no data needed) | `figures/figure1_pipeline.png` |
| Table 3: baselines | `baselines/diplomacy_tfidf_lr.py`, `baselines/decour_tfidf_lr.py` | `diplomacy_baseline_summary_v2grid.json`, `decour_baseline_summary_v2.json`, `decour_baseline_per_fold_v2.csv` |
| Table 4, Panel A: each kind of information against the single-statement model | `experiments/run_groups.py` | `groups_diplomacy_summary_v2.json`, `groups_decour_summary_v2.json` (key `models`), `groups_*_per_fold_v2.csv` |
| Table 4, Panel B: speaker deviation against questions and listener's reply | `analysis/dev_vs_other_groups.py` (reads `groups_*_per_fold_v2.csv`) | `dev_vs_other_groups.csv` |
| Research question 3: all five kinds against the most informative kind | `experiments/run_groups.py` | `groups_*_summary_v2.json` (key `best_group_vs_all`) |
| Table 5 and Table C5: fine-tuned transformers and their seeds | `experiments/run_transformer.py`. Diplomacy: `colab/exp05b.ipynb`, modes `v2` and `v2-seeds`. DECOUR: `colab/exp05.ipynb`, modes `full` and `seeds decour` (learning rate 2e-5) | Diplomacy: `transformer_diplomacy_v2_summary.json`, `transformer_diplomacy_v2_per_fold.csv`, `transformer_diplomacy_v2_seed43_*`, `transformer_diplomacy_v2_seed44_*`, `transformer_diplomacy_v2_seeds.csv`. DECOUR: `transformer_decour_summary.json`, `transformer_decour_per_fold.csv`, `transformer_decour_seed43_*`, `transformer_decour_seed44_*`, `transformer_decour_seeds.csv` |
| Figure 3, Table C2 (position groups) and Table C3 (thirds) | `experiments/run_groups.py`; the figure with `analysis/thesis_figures.py` | `groups_*_bins_v2.csv`, `groups_*_thirds_v2.csv`. These files also hold F1 by position and the rows of the robustness and exploratory models |
| Table C1: pooled PR-AUC, precision and recall of all main models | `analysis/pooled_metrics.py` (reads the out-of-fold files of both baseline scripts and `run_groups.py`, and the transformer summaries, key `table_a`) | `table_c1_pooled_metrics.csv` |
| Table C4: DECOUR without the uncertain utterances | `experiments/run_groups_nounc.py` | `groups_decour_nounc_summary.json`, `groups_decour_nounc_per_fold.csv` |
| Table C6: earlier turns in a separate block (exploratory) | `experiments/run_groups.py` (CTX-sep, ALL-sep); `experiments/run_transformer.py` (transformer against CTX-sep) | `groups_*_summary_v2.json` (models `CTX-sep` and `ALL-sep`, keys `best_group_vs_all` and `ctx_sep_vs_ctx`); transformer summaries (key `table_b`, `ctx_minus_ctx_sep (EXPLORATORY)`) |
| Section 4.6: first Diplomacy transformer run (learning rate 2e-5, 3 passes) | `experiments/run_transformer.py` via `colab/exp05.ipynb`, mode `full` | `transformer_diplomacy_summary.json`, `transformer_diplomacy_per_fold.csv` |
| Section 4.6: spread of the test scores per game in that first run (runs with SD below .001) | `analysis/transformer_first_run_spread.py` (reads the run's `transformer_diplomacy_oof.csv`) | `transformer_diplomacy_first_run_spread.csv` |
| Robustness checks: speaker deviation from five earlier messages, leave-one-hearing-out, official Diplomacy split | `experiments/run_groups.py`, `analysis/dev_vs_other_groups.py`, both baseline scripts | `groups_*_summary_v2.json` (models `DEV_m5`, `ALL_m5`), `dev_vs_other_groups.csv` (rows `DEV_m5`), `decour_baseline_summary_v2.json` (key `leave_one_hearing_out`), `diplomacy_baseline_summary_v2grid.json` (key `official_split`) |
| Methods, pipeline checks: reproduction of Kim et al. and labels shuffled within each game or hearing | both baseline scripts | `diplomacy_baseline_summary_v2grid.json` (keys `kim_settings_official_split`, `shuffled_label_check`), `decour_baseline_summary_v2.json` (key `shuffled_label_check`) |
| Methods, transformer label-shuffle check on one DECOUR fold | `experiments/run_transformer.py` mode `test` (`colab/exp05.ipynb`), then `analysis/exp05_shuffle_chance_range.py` | `test_decour.json` (key `label_shuffle`), `exp05_shuffle_chance_range.json` |
| Appendix A: descriptives of both datasets | `analysis/descriptives.py` | printed, and written to `descriptives_*.csv` |
| Table A1: labelled utterances per DECOUR hearing, with the interviewee's role | `analysis/descriptives.py` | `descriptives_decour_per_hearing.csv` |
| Table B1: transformer settings | constants at the top of `experiments/run_transformer.py` | transformer summaries (key `settings`) |
| Figures 1, 2 and 3 | `analysis/thesis_figures.py` (Figures 2 and 3 need the output of `run_groups.py`: `groups_diplomacy_oof_v2.csv` and `groups_*_bins_v2.csv`) | `figures/figure1_pipeline.png`, `figures/figure2_precision_recall_diplomacy.png`, `figures/figure3_gain_by_position.png` |

Shared code: `loaders/` reads the datasets, `features/groups.py` builds the kinds of conversational
information, and `pipeline/core.py` holds the cross-validation, tuning of C, threshold choice, metrics and
bootstrap.

## Code labels and thesis terms

| Code | Thesis |
|---|---|
| `baseline`, `tfidf_lr`, `tfidf_baseline` | single-statement model |
| `length_only` | length model |
| `majority` | majority model |
| `CTX` | earlier turns |
| `QST` | questions |
| `LIS` | listener's reply |
| `POS` | position and role |
| `DEV` | speaker deviation |
| `ALL` | all five kinds |
| `_m5` (`DEV_m5`, `ALL_m5`) | speaker deviation from five earlier messages instead of three |
| `CTX-sep`, `ALL-sep`, `ctx_sep` | earlier turns in a separate block (exploratory) |
| `noctx` / `ctx` | transformer on the target alone / with earlier turns |
| subject | interviewee (DECOUR) |
| LOSO | leave-one-interviewee-out |
| LOHO | leave-one-hearing-out |
| `_v2` (`_v2grid` for the Diplomacy baselines) | final runs |
| `EXP-..` in the `experiment` field | my own experiment numbers |

## Results

`results/` holds only the results the thesis uses: summary JSON files, per-fold tables, results per
position group (`_bins`) and per third (`_thirds`) of the feature-group models, and the seed tables of the
transformers. It also holds `table_c1_pooled_metrics.csv`, `transformer_diplomacy_first_run_spread.csv`, the
descriptives tables (`descriptives_*.csv`) and the thesis figures (`results/figures/`). The transformer
runner also writes results per position group and per third; the thesis does not use them, so they are left
out. The files with one row per
message or utterance (`*_oof*.csv`) are not published, because they contain the labels row by row. The scripts
above regenerate them from the data.

`transformer_diplomacy_summary.json` and `transformer_diplomacy_per_fold.csv` are the first Diplomacy
transformer run, which the thesis reports in Section 4.6. The final Diplomacy transformer results are the
`_v2` files.
