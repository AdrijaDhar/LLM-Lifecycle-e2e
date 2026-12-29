"""Generate the paper's figures from real, already-reported numbers only -
no interpolation, no fabricated intermediate points. Run once, commit the
output PDFs alongside the .tex source.

    uv run python paper/make_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def fig_pretrain_loss():
    # The three checkpoints actually evaluated during the v2 pretraining run.
    # Sparse by construction - plotted as discrete points, not an implied
    # smooth curve, and labeled with real step numbers (non-uniform spacing).
    steps = [8500, 49000, 51300]
    losses = [3.815, 3.651, 3.343]
    labels = ["step 8.5k", "step 49k", "annealed"]

    fig, ax = plt.subplots(figsize=(4.3, 3.0))
    ax.plot(steps, losses, "o-", color="#c1502e", markersize=7, linewidth=1.8, zorder=3)
    for s, l, lab in zip(steps, losses, labels):
        ax.annotate(f"{l:.3f}", (s, l), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9)
        ax.annotate(lab, (s, l), textcoords="offset points", xytext=(0, -16),
                    ha="center", fontsize=8, color="#555")
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss")
    ax.set_title("Pretraining v2: checkpoint validation loss", fontsize=10)
    ax.set_ylim(3.2, 3.9)
    ax.margins(x=0.15)
    fig.tight_layout()
    fig.savefig(OUT / "pretrain_loss.pdf")
    plt.close(fig)


def fig_eval_comparison():
    # Only tasks with a real published nanochat-d20 number get a comparison
    # bar; HellaSwag (Forge-only, no reference number exists) stays table-only
    # in the paper rather than being forced into a one-sided bar.
    tasks = ["ARC-Easy", "ARC-Challenge\n(norm.)"]
    forge = [0.4655, 0.2415]
    nanochat = [0.3876, 0.2807]

    x = range(len(tasks))
    width = 0.35
    fig, ax = plt.subplots(figsize=(4.3, 3.0))
    b1 = ax.bar([i - width / 2 for i in x], forge, width, label="Forge 135M (1.6B tok)", color="#c1502e")
    b2 = ax.bar([i + width / 2 for i in x], nanochat, width, label="nanochat d20 (11.2B tok)", color="#5fc2b6")
    ax.axhline(0.25, color="#999", linestyle="--", linewidth=1, label="4-choice chance")
    ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(list(x))
    ax.set_xticklabels(tasks)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 0.55)
    ax.set_title("lm-evaluation-harness, 5-shot", fontsize=10)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "eval_comparison.pdf")
    plt.close(fig)


def fig_stage_losses():
    # Validation loss at the end of each post-pretraining stage. Different
    # loss definitions per stage (plain CE / masked CE / DPO's log-sigmoid) -
    # NOT directly comparable in magnitude across stages, so plotted as
    # separate labeled points rather than one connected line implying a
    # single continuous quantity.
    stages = ["Pretrain\n(final)", "SFT\n(smoltalk)", "SFT\n(+code)", "DPO"]
    losses = [3.343, 1.702, 1.663, 0.647]
    colors = ["#c1502e", "#e0a458", "#e0a458", "#5fc2b6"]

    fig, ax = plt.subplots(figsize=(4.3, 3.0))
    bars = ax.bar(stages, losses, color=colors, width=0.6)
    ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=3)
    ax.set_ylabel("validation loss (stage-specific)")
    ax.set_title("Final validation loss per stage", fontsize=10)
    ax.set_ylim(0, 4.0)
    fig.tight_layout()
    fig.savefig(OUT / "stage_losses.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_pretrain_loss()
    fig_eval_comparison()
    fig_stage_losses()
    print(f"wrote 3 figures to {OUT}")
