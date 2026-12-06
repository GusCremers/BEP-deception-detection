"""Load DECOUR (Fornaciari & Poesio, 2012; original release, 35 XML hearings).

Only the anonymised token layer (<token>) is used as text. The interviewee of a hearing is the speaker whose
role equals the header field typesub.

- turn_index: position of the turn among all turns of the hearing, 1-based (equals the XML attribute nrgen).
- exchange_index: number of the question-answer exchange; exchange k ends with the k-th interviewee turn.
- questioner: speaker of the last interviewer turn before the interviewee turn.
- y = 1 for "false", 0 for "true" or "uncertain".
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd

LABELS = ("true", "uncertain", "false")
UNLABELLED = "x"  # class of interviewer utterances

EXPECTED = {
    "hearings": 35, "utterances": 3015, "false": 945, "true": 1202, "uncertain": 868, "subjects": 31,
    "subjects_in_2_hearings": 4,
    "transitions": {"interviewee->interviewee": 0, "interviewer->interviewee": 2094, "interviewer->interviewer": 260},
    "same_questioner_consecutive_exchanges": (1816, 2059),  # (same, number of consecutive exchange pairs)
}


def hearing_files(data_dir):
    files = sorted(Path(data_dir).rglob("decour*.xml"))
    if not files:
        raise FileNotFoundError(f"no decour*.xml files under {data_dir}")
    return files


def _parse_hearing(path):
    """Header fields and the turns of one hearing, in document order, with exchange indices."""
    root = ET.parse(path).getroot()
    header = root.find("header").attrib
    hearing_id, subject_id, subject_type = header["idhear"], header["idsub"], header["typesub"]
    turns = root.findall("turn")
    nrgen = [int(t.attrib["nrgen"]) for t in turns]
    if nrgen != list(range(1, len(turns) + 1)):
        raise ValueError(f"hearing {hearing_id}: turns are not numbered 1..n in document order")
    parsed, exchange = [], 0
    for position, turn in enumerate(turns, start=1):
        is_interviewee = turn.attrib["speaker"] == subject_type
        if is_interviewee:
            exchange += 1
        utterances = turn.findall("utterance")
        parsed.append({
            "turn_index": position,
            "speaker": turn.attrib["speaker"],
            "is_interviewee": is_interviewee,
            # interviewer turns get the exchange of the NEXT interviewee turn; filled in below
            "exchange_index": exchange if is_interviewee else None,
            "classes": [u.attrib.get("class", UNLABELLED) for u in utterances],
            # token layer only (anonymised); tokens are already separated by whitespace
            "tokens": [" ".join((u.findtext("token") or "").split()) for u in utterances],
        })
    next_exchange = None
    for t in reversed(parsed):  # interviewer turns belong to the exchange that the next interviewee turn closes
        if t["is_interviewee"]:
            next_exchange = t["exchange_index"]
        else:
            t["exchange_index"] = next_exchange
    return hearing_id, subject_id, subject_type, parsed


def load_decour_turns(data_dir):
    """All turns of all hearings in order: hearing_id, subject_id, turn_index, speaker, is_interviewee,
    exchange_index (Int64, NA after the last interviewee turn), utterance_tokens (list of token-layer texts)."""
    rows = []
    for path in hearing_files(data_dir):
        hearing_id, subject_id, _, turns = _parse_hearing(path)
        for t in turns:
            rows.append({"hearing_id": hearing_id, "subject_id": subject_id, "turn_index": t["turn_index"],
                         "speaker": t["speaker"], "is_interviewee": t["is_interviewee"],
                         "exchange_index": t["exchange_index"], "utterance_tokens": t["tokens"]})
    turns = pd.DataFrame(rows)
    turns["exchange_index"] = turns["exchange_index"].astype("Int64")
    return turns


def load_decour(data_dir):
    """One row per labelled interviewee utterance (see module docstring for the column definitions)."""
    rows, problems = [], []
    for path in hearing_files(data_dir):
        hearing_id, subject_id, subject_type, turns = _parse_hearing(path)
        utt_in_hearing, last_interviewer = 0, None
        for t in turns:
            if not t["is_interviewee"]:
                last_interviewer = t["speaker"]
                labelled = [c for c in t["classes"] if c != UNLABELLED]
                if labelled:
                    problems.append(f"hearing {hearing_id} turn {t['turn_index']}: {len(labelled)} labelled "
                                    f"utterance(s) in an interviewer turn")
                continue
            if last_interviewer is None:
                problems.append(f"hearing {hearing_id} turn {t['turn_index']}: interviewee turn without a preceding "
                                f"interviewer turn")
            if not t["classes"]:
                problems.append(f"hearing {hearing_id} turn {t['turn_index']}: interviewee turn without utterances")
            for utt_in_turn, (label, text) in enumerate(zip(t["classes"], t["tokens"]), start=1):
                if label not in LABELS:
                    problems.append(f"hearing {hearing_id} turn {t['turn_index']}: interviewee utterance with "
                                    f"class {label!r}")
                    continue
                utt_in_hearing += 1
                rows.append({
                    "hearing_id": hearing_id, "subject_id": subject_id, "subject_type": subject_type,
                    "turn_index": t["turn_index"], "utt_index_in_turn": utt_in_turn,
                    "utt_index_in_hearing": utt_in_hearing, "exchange_index": t["exchange_index"],
                    "questioner": last_interviewer, "text": text, "label": label, "y": int(label == "false"),
                })
    if problems:
        raise SystemExit("DECOUR PARSE CHECK FAILED:\n  " + "\n  ".join(problems))
    return pd.DataFrame(rows)


def turn_transitions(turns):
    """Counts of speaker-type transitions between consecutive turns, summed over hearings."""
    counts = {"interviewee->interviewee": 0, "interviewee->interviewer": 0,
              "interviewer->interviewee": 0, "interviewer->interviewer": 0}
    for _, hearing in turns.groupby("hearing_id", sort=True):
        kinds = ["interviewee" if v else "interviewer" for v in hearing.sort_values("turn_index").is_interviewee]
        for a, b in zip(kinds[:-1], kinds[1:]):
            counts[f"{a}->{b}"] += 1
    return counts


def same_questioner_consecutive(df):
    """(number of consecutive exchange pairs within a hearing with the same questioner, number of pairs)."""
    exchanges = df.drop_duplicates(["hearing_id", "exchange_index"]).sort_values(["hearing_id", "exchange_index"])
    same = pairs = 0
    for _, hearing in exchanges.groupby("hearing_id", sort=True):
        q = hearing.questioner.tolist()
        pairs += len(q) - 1
        same += sum(a == b for a, b in zip(q[:-1], q[1:]))
    return same, pairs


def check_expected_counts(df, turns):
    """Print found vs expected counts and stop if any differ. Returns the check table."""
    found = {
        "hearings": df.hearing_id.nunique(), "utterances": len(df),
        **{label: int((df.label == label).sum()) for label in LABELS},
        "subjects": df.subject_id.nunique(),
        "subjects_in_2_hearings": int((df.groupby("subject_id").hearing_id.nunique() == 2).sum()),
    }
    transitions = turn_transitions(turns)
    found["transitions"] = {k: transitions[k] for k in EXPECTED["transitions"]}
    found["same_questioner_consecutive_exchanges"] = same_questioner_consecutive(df)
    # a hearing with no labelled utterance would be missing from df: count the hearings of the turns table too
    if found["hearings"] != turns.hearing_id.nunique():
        found["hearings"] = f"{found['hearings']} (with labelled utterances) vs {turns.hearing_id.nunique()} (files)"

    table = pd.DataFrame([{"check": k, "found": str(found[k]), "expected": str(e), "passed": found[k] == e}
                          for k, e in EXPECTED.items()])
    print(table.to_string(index=False))
    if not table.passed.all():
        raise SystemExit("DECOUR data check failed:\n" + table[~table.passed].to_string(index=False))
    return table
