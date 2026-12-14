"""Spread of the test scores per game in the first Diplomacy transformer run (learning rate 2e-5, 3 passes).

A run whose test scores hardly vary gives (almost) the same score to every message, so its ranking says nothing.
Needs results/transformer_diplomacy_oof.csv of that run.
Run from the project root:  python analysis/transformer_first_run_spread.py
"""
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def main():
    df = pd.read_csv(RESULTS_DIR / "transformer_diplomacy_oof.csv")
    rows = []
    for model in ("noctx", "ctx"):
        for game, scores in df.groupby("fold")[f"score_{model}"]:
            rows.append({"model": model, "game": game, "test_score_sd": scores.std(),
                         "distinct_scores": scores.nunique()})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format="%.6f"))
    flat = table[table.test_score_sd < 0.001]
    print(f"\n{len(flat)} of {len(table)} runs have a test score SD below .001:")
    print(flat.to_string(index=False, float_format="%.6f"))
    table.to_csv(RESULTS_DIR / "transformer_diplomacy_first_run_spread.csv", index=False)


if __name__ == "__main__":
    main()
