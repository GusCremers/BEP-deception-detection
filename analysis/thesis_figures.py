"""The three figures of the thesis, written to results/figures/.

Figure 1: the two modelling pipelines (a drawing, no data).
Figure 2: pooled precision-recall curve of the single-statement model on Diplomacy.
Figure 3: mean paired PR-AUC gain per position group for each kind of conversational information.
Needs the output of experiments/run_groups.py (groups_diplomacy_oof_v2.csv and groups_*_bins_v2.csv).
Run from the project root:  python analysis/thesis_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DPI = 300
INK, MUTED, GRID, ACCENT = "#222222", "#666666", "#e6e6e6", "#2a78d6"
KINDS = {"CTX": "Earlier turns", "QST": "Questions", "LIS": "Listener's\nreply", "POS": "Position\nand role",
         "DEV": "Speaker\ndeviation", "ALL": "All five\nkinds"}
DATASETS = {"diplomacy": "Diplomacy", "decour": "DECOUR"}

plt.rcParams.update({"font.family": "Calibri", "font.size": 9, "axes.linewidth": 0.8,
                     "xtick.major.width": 0.8, "ytick.major.width": 0.8})


def apa(value, decimals):
    """Number in APA style: no leading zero and a real minus sign."""
    text = f"{abs(value):.{decimals}f}"
    text = text[1:] if text.startswith("0.") else text
    return "−" + text if value < 0 and float(text) != 0 else text


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def box(ax, x, y, width, height, text, fill):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=0.9, edgecolor=INK, facecolor=fill))
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=8, color=INK,
            linespacing=1.2)


def figure1(path):
    rows = [
        (2.1, "Logistic regressions (baselines and interpretable model)",
         ["Statement\n(+ one kind of\nconversational\ninformation)",
          "TF-IDF of the text\n(+ rescaled\nfeature columns)",
          "Logistic regression\n(C chosen by inner\ncross-validation)",
          "Score per\nstatement", "Threshold\n(best F1 for lies\non training data)", "Lie /\nnot a lie"]),
        (0.05, "Fine-tuned transformer",
         ["Statement\n(+ earlier turns as\na second text)",
          "Tokens\n(max. 256; oldest\ncontext cut first)",
          "Pretrained model,\nfine-tuned on the\ntraining part",
          "Score per\nstatement", "Threshold\n(best F1 for lies\non held-out games\nor interviewees)",
          "Lie /\nnot a lie"]),
    ]
    width, gap, height = 2.0, 0.3, 1.25
    xs = [i * (width + gap) for i in range(6)]
    fig, ax = plt.subplots(figsize=(6.25, 2.4))
    ax.set_xlim(-0.05, xs[-1] + width + 0.05)
    ax.set_ylim(0, 3.75)
    ax.axis("off")
    for y, title, texts in rows:
        ax.text(0, y + height + 0.15, title, fontsize=9, fontstyle="italic", color=INK, va="bottom")
        for i, (x, text) in enumerate(zip(xs, texts)):
            box(ax, x, y, width, height, text, "#f2f2f2" if i in (3, 5) else "#ffffff")  # grey: outputs
            if i:
                ax.annotate("", xy=(x - 0.03, y + height / 2), xytext=(xs[i - 1] + width + 0.03, y + height / 2),
                            arrowprops=dict(arrowstyle="-|>", color=INK, linewidth=0.9, shrinkA=0, shrinkB=0))
    fig.tight_layout(pad=0.1)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def figure2(path):
    df = pd.read_csv(RESULTS_DIR / "groups_diplomacy_oof_v2.csv", usecols=["y", "score_baseline"])
    precision, recall, _ = precision_recall_curve(df.y, df.score_baseline)
    # drop the (recall 0, precision 1) end point that scikit-learn adds
    precision, recall = precision[:-1], recall[:-1]
    share_of_lies = df.y.mean()

    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.step(recall, precision, where="post", color=ACCENT, linewidth=1.6, zorder=3)
    ax.axhline(share_of_lies, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.1, zorder=2)
    ax.text(0.30, 0.125, "Single-statement model", color=INK, fontsize=9, va="bottom")
    ax.text(0.99, share_of_lies - 0.012, f"Random ranking (share of lies, {apa(share_of_lies, 3)})", color=MUTED,
            fontsize=9, ha="right", va="top")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Recall (share of all lies among the top k)")
    ax.set_ylabel("Precision (share of lies in the top k)")
    formatter = FuncFormatter(lambda v, _: apa(v, 1))
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    ap = average_precision_score(df.y, df.score_baseline)
    print(f"Figure 2: pooled AP {apa(ap, 3)}, share of lies {apa(share_of_lies, 3)}, n = {len(df)}")


def figure3(path):
    fig, axes = plt.subplots(2, len(KINDS), figsize=(6.25, 4.4), sharex=True, sharey="row")
    for row, (dataset, name) in enumerate(DATASETS.items()):
        bins = pd.read_csv(RESULTS_DIR / f"groups_{dataset}_bins_v2.csv")
        groups = list(dict.fromkeys(bins.position_bin))
        for col, (code, label) in enumerate(KINDS.items()):
            ax = axes[row, col]
            ax.axhline(0, color="#555555", linewidth=0.8, zorder=1)
            gains = bins[bins.model == code].set_index("position_bin").loc[groups]
            for g, r in enumerate(gains.itertuples()):
                clear = r.ci_low > 0 or r.ci_high < 0  # filled point: the interval excludes zero
                ax.plot([g, g], [r.ci_low, r.ci_high], color=ACCENT, linewidth=1.4, zorder=2)
                ax.plot(g, r.gain, "o", markersize=5, zorder=3, markeredgewidth=1.2, markeredgecolor=ACCENT,
                        markerfacecolor=ACCENT if clear else "white")
            if row == 0:
                ax.set_title(label, fontsize=9, color=INK, va="bottom")
            if col == 0:
                ax.set_ylabel(f"{name}\nGain in PR-AUC", fontsize=9)
            ax.yaxis.set_major_locator(MultipleLocator(0.05))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: apa(v, 2)))
            ax.set_xlim(-0.6, len(groups) - 0.4)
            ax.set_xticks(range(len(groups)), [g.replace("-", "–") for g in groups], fontsize=8, rotation=45,
                          ha="right", rotation_mode="anchor")
            ax.tick_params(axis="y", labelsize=8)
            style(ax)
    fig.supxlabel("Position in the conversation", fontsize=9)
    fig.tight_layout(pad=0.3, h_pad=0.8, w_pad=0.4)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure1(FIGURES_DIR / "figure1_pipeline.png")
    figure2(FIGURES_DIR / "figure2_precision_recall_diplomacy.png")
    figure3(FIGURES_DIR / "figure3_gain_by_position.png")
    print(f"wrote the figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
