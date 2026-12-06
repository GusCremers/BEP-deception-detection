"""Load the Diplomacy deception data (Peskov et al., 2020) as one row per message, in file order.

Uses train/validation/test.jsonl from https://github.com/DenisPeskoff/2020_acl_diplomacy; each line is one
conversation between two players in one game.
"""
import json
from pathlib import Path

import pandas as pd

SPLITS = ["train", "validation", "test"]
MESSAGE_FIELDS = ["messages", "sender_labels", "receiver_labels", "speakers", "receivers",
                  "absolute_message_index", "relative_message_index", "seasons", "years",
                  "game_score", "game_score_delta"]
CONVERSATION_FIELDS = ["players", "game_id"]
RECEIVER_LABEL_VALUES = {"True", "False", "NOANNOTATION"}

# Counts from my own earlier EDA on this release. check_expected_counts() stops on any difference.
EXPECTED = {
    "train": {"messages": 13132, "lies": 591, "games": [1, 2, 3, 5, 6, 7, 8, 9, 10]},
    "validation": {"messages": 1416, "lies": 56, "games": [11]},
    "test": {"messages": 2741, "lies": 240, "games": [4, 12]},
    "total": {"messages": 17289, "lies": 887, "games": list(range(1, 13))},
}
EXPECTED_SPEAKERS = 83  # distinct (game, country) pairs


def find_file(data_dir, split):
    hits = sorted(Path(data_dir).rglob(f"{split}.jsonl"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected exactly one {split}.jsonl under {data_dir}, found {hits}")
    return hits[0]


def load_conversations(data_dir):
    """All conversations of the three files, each with an extra key 'split'."""
    conversations = []
    for split in SPLITS:
        with open(find_file(data_dir, split), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    conversation = json.loads(line)
                    conversation["split"] = split
                    conversations.append(conversation)
    return conversations


def load_diplomacy(data_dir):
    """One row per message. lie = 1 if the sender marked the message as a lie (sender_labels False)."""
    conversations = load_conversations(data_dir)
    rows = []
    for conv in conversations:
        keys = set(conv) - {"split"}
        if keys != set(MESSAGE_FIELDS + CONVERSATION_FIELDS):
            raise ValueError(f"game {conv.get('game_id')}: unexpected keys {sorted(keys)}")
        n = len(conv["messages"])
        lengths = {k: len(conv[k]) for k in MESSAGE_FIELDS}
        if set(lengths.values()) != {n}:
            raise ValueError(f"game {conv['game_id']}: per-message lists differ in length {lengths}")
        if conv["relative_message_index"] != list(range(n)):
            raise ValueError(f"game {conv['game_id']}: messages are not in order")

        game_id = conv["game_id"]
        conversation_id = f"{game_id}_{'-'.join(sorted(conv['players']))}"
        for i in range(n):
            sender_label = conv["sender_labels"][i]
            if not isinstance(sender_label, bool):
                raise ValueError(f"game {game_id}: sender label {sender_label!r} is not True/False")
            receiver_label = str(conv["receiver_labels"][i])
            if receiver_label not in RECEIVER_LABEL_VALUES:
                raise ValueError(f"game {game_id}: unexpected receiver label {receiver_label!r}")
            rows.append({
                "game_id": game_id,
                "conversation_id": conversation_id,
                "message_index": i,
                "absolute_message_index": conv["absolute_message_index"][i],
                "speaker": conv["speakers"][i],
                "receiver": conv["receivers"][i],
                "season": conv["seasons"][i],
                "year": int(conv["years"][i]),
                "game_score_delta": int(conv["game_score_delta"][i]),  # sender minus receiver supply centres
                "text": conv["messages"][i],
                "lie": int(not sender_label),
                "receiver_label": receiver_label,
                "split": conv["split"],
            })
    df = pd.DataFrame(rows)
    df.attrs["n_conversations"] = len(conversations)
    df.attrs["n_empty_conversations"] = sum(len(c["messages"]) == 0 for c in conversations)
    return df


def check_expected_counts(df):
    """Print found vs expected counts; raise if anything differs from EXPECTED."""
    errors = []
    print(f"{'split':<11} {'messages':>15} {'lies':>11}  games")
    for split, expected in EXPECTED.items():
        part = df if split == "total" else df[df.split == split]
        found = {"messages": len(part), "lies": int(part.lie.sum()), "games": sorted(part.game_id.unique().tolist())}
        print(f"{split:<11} {found['messages']:>6} (exp {expected['messages']:>5}) "
              f"{found['lies']:>4} (exp {expected['lies']:>3})  {found['games']}")
        errors += [f"{split} {k}: found {found[k]}, expected {expected[k]}" for k in expected if found[k] != expected[k]]
    n_speakers = len(df[["game_id", "speaker"]].drop_duplicates())
    print(f"distinct (game, speaker) pairs: {n_speakers} (exp {EXPECTED_SPEAKERS})")
    if n_speakers != EXPECTED_SPEAKERS:
        errors.append(f"speakers: found {n_speakers}, expected {EXPECTED_SPEAKERS}")
    print(f"conversations: {df.attrs['n_conversations']} jsonl lines, "
          f"{df.attrs['n_empty_conversations']} of them with 0 messages")
    if errors:
        raise SystemExit("DATA CHECK FAILED:\n  " + "\n  ".join(errors))
