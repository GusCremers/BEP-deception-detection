"""Descriptives: lie rate per Diplomacy game and label counts per DECOUR subject, plus two figures.

Figure 2 reads the per-fold PR-AUC from the Diplomacy baseline, so run baselines/diplomacy_tfidf_lr.py first.
Run from the project root:  python analysis/descriptives.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loaders.decour import load_decour  # noqa: E402
from loaders.diplomacy import load_diplomacy  # noqa: E402

RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DECOUR_DIR = ROOT / "data" / "decour" / "DECOUR_2012_original"
DPI = 200
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"tfidf_lr": "#2a78d6", "length_only": "#eb6834", "majority": "#8a8984"}
LABELS = {"tfidf_lr": "TF-IDF + LR", "length_only": "Length only", "majority": "Majority (= game lie rate)"}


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


def diplomacy_per_fold_pr_auc():
    summary = json.loads((RESULTS_DIR / "diplomacy_baseline_summary_v2grid.json").read_text(encoding="utf-8"))
    per_model = {m: pd.DataFrame(summary["leave_one_game_out"][m]["per_fold"]).set_index("game").pr_auc
                 for m in COLORS}
    return pd.DataFrame(per_model).rename_axis("game").reset_index()


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def reference_line(ax, value, text, side="right"):
    ax.axhline(value, color=INK_MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate(text, xy=(1 if side == "right" else 0, value), xycoords=("axes fraction", "data"), xytext=(0, 3),
                textcoords="offset points", ha=side, va="bottom", fontsize=8.5, color=INK_MUTED)


def figure_lie_rate(table, overall_rate, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(table.game.astype(str), table.lie_rate, width=0.7, color=COLORS["tfidf_lr"], zorder=2)
    for x, rate in enumerate(table.lie_rate):
        ax.annotate(f"{100 * rate:.1f}%", xy=(x, rate), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color=INK)
    reference_line(ax, overall_rate, f"all games {100 * overall_rate:.1f}%")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
    ax.set_xlabel("Game", color=INK)
    ax.set_ylabel("Lie rate (share of messages)", color=INK)
    ax.set_title("Diplomacy: lie rate per game", loc="left", color=INK, fontsize=11)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


def figure_per_fold_pr_auc(folds, base_rate, path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    offsets = {"majority": -0.22, "length_only": 0.0, "tfidf_lr": 0.22}
    x = folds.game.to_numpy()
    for model, offset in offsets.items():
        ax.scatter(x + offset, folds[model], s=34, color=COLORS[model], edgecolor="white", linewidth=1,
                   label=f"{LABELS[model]} (mean {folds[model].mean():.3f})", zorder=3)
    reference_line(ax, base_rate, f"base rate, all games {base_rate:.3f}", side="left")
    ax.set_xticks(x)
    ax.set_ylim(0, 1.2 * folds[list(offsets)].to_numpy().max())  # room for the legend
    ax.set_xlabel("Held-out game (leave-one-game-out fold)", color=INK)
    ax.set_ylabel("PR-AUC (average precision)", color=INK)
    ax.set_title("Diplomacy: PR-AUC per fold", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3, labelcolor=INK,
              handletextpad=0.1, columnspacing=1.0, borderaxespad=0.3)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)


def main():
    diplomacy, decour = diplomacy_per_game(), decour_per_subject()
    lie_rate = diplomacy.lies.sum() / diplomacy.messages.sum()
    print(diplomacy.to_string(index=False, float_format="%.4f"))
    print(f"all games: {diplomacy.messages.sum()} messages, {diplomacy.lies.sum()} lies ({100 * lie_rate:.2f}%)\n")
    print(decour.to_string(index=False, float_format="%.1f"))
    print(f"all subjects: {decour.utterances.sum()} utterances, {decour['false'].sum()} false")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    diplomacy.to_csv(RESULTS_DIR / "descriptives_diplomacy_per_game.csv", index=False)
    decour.to_csv(RESULTS_DIR / "descriptives_decour_per_subject.csv", index=False)
    figure_lie_rate(diplomacy, lie_rate, FIGURES_DIR / "fig1_diplomacy_lie_rate_per_game.png")
    figure_per_fold_pr_auc(diplomacy_per_fold_pr_auc(), lie_rate, FIGURES_DIR / "fig2_diplomacy_per_fold_pr_auc.png")


if __name__ == "__main__":
    main()
