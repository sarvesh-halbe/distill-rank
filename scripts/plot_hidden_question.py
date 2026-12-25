#!/usr/bin/env python3
"""Draw how well each model ranks when it cannot see the question (seed 0)."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, GREY = "#257de0", "#191919", "#666666"
MODELS = [("sft", "SFT"), ("on_policy_grpo", "On-policy GRPO"),
          ("offline_kd", "Offline distillation"), ("untrained", "Untrained")]


def main():
    with open(ROOT / "results/hidden_question.csv") as f:
        rows = {r["model"]: r for r in csv.DictReader(f)}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=200, sharey=True)
    for ax, (test, title) in zip(axes, [("validation", "Validation"),
                                        ("mair11_hard", "Harder MAIR-11 (main test)")]):
        chance = float(rows["random_order"][test])
        for y, (model, _) in enumerate(MODELS):
            value = float(rows[model][test])
            ax.barh(y, value, height=0.5, color=BLUE)
            ax.text(max(value, chance) + 0.012, y, f"{value:.3f}", va="center", color=INK, fontsize=9)
        ax.axvline(chance, color=INK, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.text(chance + 0.012, -0.62, f"random order {chance:.3f}", color=INK, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=10, pad=8)
        ax.set_yticks(range(len(MODELS)), [name for _, name in MODELS])
        ax.set_xlim(0, 0.8)
        ax.set_ylim(len(MODELS) - 0.5, -0.9)
        ax.tick_params(length=0, colors=GREY)
        ax.tick_params(axis="y", colors=INK)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.supxlabel("Score with the question hidden (nDCG@6, ties averaged)", color=GREY, fontsize=9)
    fig.suptitle("SFT learned what a good passage looks like, and that only pays off on validation",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(ROOT / "figures/hidden_question.png")


if __name__ == "__main__":
    main()
