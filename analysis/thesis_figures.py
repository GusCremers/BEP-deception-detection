"""The two data figures of the thesis, written to results/figures/.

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
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DPI = 300
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
KINDS = {"CTX": "Earlier turns", "QST": "Questions", "LIS": "Listener's reply", "POS": "Position and role",
         "DEV": "Speaker deviation"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MARKERS = ["o", "s", "^", "D", "v"]
DATASETS = {"diplomacy": ("Diplomacy", 12, "games", 0.02), "decour": ("DECOUR", 31, "interviewees", 0.05)}

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10})


def apa(value, decimals):
    """Number in APA style: no leading zero and a real minus sign."""
    text = f"{value:.{decimals}f}".replace("0.", ".", 1) if abs(value) < 1 else f"{value:.{decimals}f}"
    return text.replace("-", "\u2212")


def apa_axis(ax, decimals):
    formatter = FuncFormatter(lambda v, _: apa(v, decimals))
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def figure2(path):
    df = pd.read_csv(RESULTS_DIR / "groups_diplomacy_oof_v2.csv", usecols=["y", "score_baseline"])
    precision, recall, _ = precision_recall_curve(df.y, df.score_baseline)
    # drop the (recall 0, precision 1) end point that scikit-learn adds
    precision, recall = precision[:-1], recall[:-1]
    share_of_lies = df.y.mean()

    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    ax.step(recall, precision, where="post", color=COLORS[0], linewidth=2, label="Single-statement model")
    ax.axhline(share_of_lies, color=MUTED, linestyle=(0, (4, 3)), linewidth=1.2,
               label=f"Random ranking ({apa(share_of_lies, 3)})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Recall (share of all lies among the top k)")
    ax.set_ylabel("Precision (share of lies in the top k)")
    apa_axis(ax, 1)
    ax.grid(color=GRID, linewidth=0.6)
    clean(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    ap = average_precision_score(df.y, df.score_baseline)
    print(f"Figure 2: pooled AP {ap:.4f}, share of lies {share_of_lies:.4f}, n = {len(df)}")


def gain_panel(ax, dataset):
    title, n_folds, unit, step = DATASETS[dataset]
    bins = pd.read_csv(RESULTS_DIR / f"groups_{dataset}_bins_v2.csv")
    groups = list(dict.fromkeys(bins.position_bin))
    baseline = bins[bins.model == "baseline"].set_index("position_bin")
    used = [int(baseline.n_folds_used[g]) for g in groups]

    ax.axhline(0, color="#555555", linewidth=0.8, zorder=1)
    for k, (code, name) in enumerate(KINDS.items()):
        rows = bins[bins.model == code].set_index("position_bin").loc[groups]
        x = [g + (k - 2) * 0.15 for g in range(len(groups))]  # spread the five kinds around each group
        ax.vlines(x, rows.ci_low, rows.ci_high, color=COLORS[k], linewidth=1.5, capstyle="projecting",
                  zorder=2)
        ax.plot(x, rows.gain, marker=MARKERS[k], color=COLORS[k], markersize=5.5, markeredgecolor="white",
                markeredgewidth=0.6, linestyle="none", zorder=3, label=name)
    ax.set_xticks(range(len(groups)), [g.replace("-", "\u2013") for g in groups])
    ax.set_xlabel(f"Position in the conversation\n(folds used: {' / '.join(map(str, used))} of {n_folds} {unit})",
                  fontsize=9)
    ax.set_title(title, fontsize=10, fontstyle="italic")
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: apa(v, 2)))
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    clean(ax)
    print(f"Figure 3 {title}: groups {groups}, folds used {used}")


def figure3(path):
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.7))
    for ax, dataset in zip(axes, DATASETS):
        gain_panel(ax, dataset)
    axes[0].set_ylabel("Gain in PR-AUC")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8.5, handletextpad=0.3,
               columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure2(FIGURES_DIR / "figure2_precision_recall_diplomacy.png")
    figure3(FIGURES_DIR / "figure3_gain_by_position.png")
    print(f"wrote the figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
