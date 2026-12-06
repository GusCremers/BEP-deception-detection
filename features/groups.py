"""Conversational feature groups, one function per group.

Each function takes the target table of a dataset (one row per labelled message / utterance, in conversation
order) and returns the group's columns with the same index. turns is the DECOUR table of all turns.
"""
import re

import numpy as np
import pandas as pd

CONTEXT_TURNS = 3
QUESTION_WORD = re.compile(r"\s*(who|what|when|where|why|how)\b", re.IGNORECASE)
QUESTIONER_ROLE = {"judge": "judge", "pros": "prosecutor", "pros2": "prosecutor", "law": "lawyer", "law2": "lawyer"}


def log_words(text):
    return float(np.log1p(len(text.split())))


def is_question(text, dataset):
    """1 if the text contains '?' or (Diplomacy only) its first word is who/what/when/where/why/how."""
    return int("?" in text or (dataset == "diplomacy" and QUESTION_WORD.match(text) is not None))


def decour_hearings(turns):
    """Per hearing, its turns in order (list position = turn_index - 1), each with its text (utterances joined) and,
    for interviewee turns, the questioner (speaker of the last interviewer turn before it)."""
    hearings = {}
    for hearing_id, hearing in turns.sort_values(["hearing_id", "turn_index"]).groupby("hearing_id"):
        last_interviewer, rows = None, []
        for t in hearing.itertuples():
            rows.append({"turn_index": t.turn_index, "speaker": t.speaker, "is_interviewee": t.is_interviewee,
                         "questioner": last_interviewer if t.is_interviewee else None,
                         "utterances": t.utterance_tokens, "text": " ".join(t.utterance_tokens)})
            if not t.is_interviewee:
                last_interviewer = t.speaker
        hearings[hearing_id] = rows
    return hearings


def build_context(df, dataset, turns=None):
    """Previous 3 turns within the speaker pair (context_turns, their indices in context_ids), plus for DECOUR the
    interviewee's earlier utterances in the target's own turn (context_own); context_text = all of it (CTX-sep),
    text_ctx = all of it + target text (CTX)."""
    rows = {}
    if dataset == "diplomacy":
        for _, conv in df.groupby("conversation_id", sort=False):
            texts = conv.text.tolist()
            for i, idx in enumerate(conv.index):
                start = max(0, i - CONTEXT_TURNS)
                rows[idx] = (list(range(start, i)), texts[start:i], [])
    else:
        hearings = decour_hearings(turns)
        for r in df.itertuples():
            hearing = hearings[r.hearing_id]
            own_turn = hearing[r.turn_index - 1]
            assert own_turn["questioner"] == r.questioner, "questioner differs from the loader"
            # pair sequence: the questioner's turns and the interviewee turns that answer this questioner
            pair = [t for t in hearing[:r.turn_index - 1]
                    if (t["questioner"] if t["is_interviewee"] else t["speaker"]) == r.questioner][-CONTEXT_TURNS:]
            rows[r.Index] = ([t["turn_index"] for t in pair], [t["text"] for t in pair],
                             own_turn["utterances"][:r.utt_index_in_turn - 1])
    context = pd.DataFrame.from_dict(rows, orient="index", columns=["context_ids", "context_turns", "context_own"])
    context = context.loc[df.index]
    context["context_text"] = [" ".join(window + own) for window, own
                               in zip(context.context_turns, context.context_own)]
    context["text_ctx"] = [" ".join(window + own + [text]) for window, own, text
                           in zip(context.context_turns, context.context_own, df.text)]
    return context


def question_features(df, context, dataset):
    """is_question of the target and the number of context-window turns that are questions (0-3)."""
    return pd.DataFrame({"is_question": [is_question(t, dataset) for t in df.text],
                         "n_context_questions": [sum(is_question(t, dataset) for t in window)
                                                 for window in context.context_turns]}, index=df.index)


def listener_features(df, dataset, turns=None):
    """The reply (Diplomacy: next message if from the other player; DECOUR: next interviewer turn): has_reply,
    reply_is_question and reply_length = log(1 + words), 0 without a reply. Uses information AFTER the target."""
    if dataset == "diplomacy":
        conv = df.groupby("conversation_id", sort=False)
        next_text, next_speaker = conv.text.shift(-1), conv.speaker.shift(-1)
        replies = [text if pd.notna(nxt) and nxt != speaker else None
                   for text, nxt, speaker in zip(next_text, next_speaker, df.speaker)]
    else:
        hearings = decour_hearings(turns)
        replies = [next((t["text"] for t in hearings[h][turn:] if not t["is_interviewee"]), None)
                   for h, turn in zip(df.hearing_id, df.turn_index)]
    return pd.DataFrame({"has_reply": [int(r is not None) for r in replies],
                         "reply_is_question": [is_question(r, dataset) if r is not None else 0 for r in replies],
                         "reply_length": [log_words(r) if r is not None else 0.0 for r in replies]}, index=df.index)


def position_features(df, dataset):
    """Diplomacy: log(1 + position in the conversation) and the sender-minus-receiver score; DECOUR:
    log(1 + exchange_index) and the questioner's role (judge / prosecutor / lawyer / other)."""
    if dataset == "diplomacy":
        return pd.DataFrame({"log_position": np.log1p(df.message_index + 1),
                             "score_delta": df.game_score_delta}, index=df.index)
    return pd.DataFrame({"log_position": np.log1p(df.exchange_index.astype(float)),
                         "questioner_role": df.questioner.map(QUESTIONER_ROLE).fillna("other")}, index=df.index)


def deviation_features(df, dataset, m=3):
    """log(1 + words) minus its mean over the speaker's earlier messages in the conversation (DECOUR: the
    interviewee's earlier utterances in the hearing); 0 with few_history = 1 if there are fewer than m earlier ones."""
    keys = [df.conversation_id, df.speaker] if dataset == "diplomacy" else [df.hearing_id]
    words = df.text.map(log_words)
    history = words.groupby(keys, sort=False)
    few = history.cumcount() < m
    earlier_mean = history.transform(lambda s: s.shift().expanding().mean())
    return pd.DataFrame({f"deviation_m{m}": np.where(few, 0.0, words - earlier_mean),
                         f"few_history_m{m}": few.astype(int)}, index=df.index)
