"""Descriptives: lie rate per Diplomacy game and label counts per DECOUR subject and per hearing.

Run from the project root:  python analysis/descriptives.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loaders.decour import load_decour  # noqa: E402
from loaders.diplomacy import load_diplomacy  # noqa: E402

RESULTS_DIR = ROOT / "results"
DECOUR_DIR = ROOT / "data" / "decour" / "DECOUR_2012_original"
# XML header field typesub: defwit = Witness, def = Defendant, expwit = Expert witness, vic = Victim (totals 19 / 14 / 1 / 1 match Table A1 and Fornaciari & Poesio, 2012)
ROLES = {"defwit": "Witness", "def": "Defendant", "expwit": "Expert witness", "vic": "Victim"}


def diplomacy_per_game():
    df = load_diplomacy(ROOT / "data")
    table = df.groupby("game_id").lie.agg(messages="size", lies="sum").rename_axis("game").reset_index()
    table["lie_rate"] = table.lies / table.messages
    return table


def decour_per_subject():
    df = load_decour(DECOUR_DIR)
    grouped = df.groupby("subject_id")
    counts = df.groupby(["subject_id", "label"]).size().unstack("label", fill_value=0)
    table = pd.DataFrame({
        "hearings": grouped.hearing_id.agg(lambda h: "+".join(sorted(set(h)))),
        "roles": grouped.subject_type.agg(lambda r: "+".join(sorted(set(r)))),
        "utterances": grouped.size(),
        "false": counts["false"],
        "true": counts["true"],
        "uncertain": counts["uncertain"],
    })
    table["non_false"] = table.true + table.uncertain
    table["pct_false"] = 100 * table["false"] / table.utterances
    return table.rename_axis("subject").reset_index()


def decour_per_hearing():
    df = load_decour(DECOUR_DIR)
    table = df.groupby("hearing_id").agg(interviewee=("subject_id", "first"), role=("subject_type", "first"),
                                         utterances=("label", "size"))
    counts = df.groupby(["hearing_id", "label"]).size().unstack("label", fill_value=0)
    table = table.join(counts[["true", "uncertain", "false"]]).rename_axis("hearing").reset_index()
    table["role"] = table.role.map(ROLES)
    return table


def main():
    diplomacy, decour, hearings = diplomacy_per_game(), decour_per_subject(), decour_per_hearing()
    lie_rate = diplomacy.lies.sum() / diplomacy.messages.sum()
    print(diplomacy.to_string(index=False, float_format="%.4f"))
    print(f"all games: {diplomacy.messages.sum()} messages, {diplomacy.lies.sum()} lies ({100 * lie_rate:.2f}%)\n")
    print(decour.to_string(index=False, float_format="%.1f"))
    print(f"all subjects: {decour.utterances.sum()} utterances, {decour['false'].sum()} false\n")
    print(hearings.to_string(index=False))
    print(f"all hearings: {len(hearings)}, roles: {hearings.role.value_counts().to_dict()}")

    RESULTS_DIR.mkdir(exist_ok=True)
    diplomacy.to_csv(RESULTS_DIR / "descriptives_diplomacy_per_game.csv", index=False)
    decour.to_csv(RESULTS_DIR / "descriptives_decour_per_subject.csv", index=False)
    hearings.to_csv(RESULTS_DIR / "descriptives_decour_per_hearing.csv", index=False)


if __name__ == "__main__":
    main()
