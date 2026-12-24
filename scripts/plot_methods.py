#!/usr/bin/env python3
"""Draw each method's lead over the untrained model (seed 0)."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, GREY = "#257de0", "#191919", "#666666"
METHODS = [("sft", "SFT"), ("off_policy_grpo", "Off-policy GRPO"),
           ("on_policy_grpo", "On-policy GRPO"), ("offline_kd", "Offline distillation")]
TESTS = [("validation", "Validation: familiar questions"),
         ("mair11-hard", "Harder MAIR-11: new kinds of questions")]


def main():
    with open(ROOT / "results/methods_seed0_vs_untrained.csv") as f:
        rows = {(r["method"], r["test"]): r for r in csv.DictReader(f)}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), dpi=200, sharey=True, sharex=True)
    for ax, (test, title) in zip(axes, TESTS):
        for y, (method, _) in enumerate(METHODS):
            r = rows[method, test]
            lead, low, high = (float(r[k]) for k in ("lead", "ci_low", "ci_high"))
            ax.plot([low, high], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.plot(lead, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(lead, y - 0.2, f"{lead:+.3f}", ha="center", color=INK, fontsize=9)
        ax.axvline(0, color=GREY, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_yticks(range(len(METHODS)), [name for _, name in METHODS])
        ax.set_xticks([-0.05, 0, 0.05, 0.10], ["-0.05", "0", "+0.05", "+0.10"])
        ax.set_xlim(-0.08, 0.14)
        ax.set_ylim(len(METHODS) - 0.5, -0.55)
        ax.tick_params(length=0, colors=GREY)
        ax.tick_params(axis="y", colors=INK)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.supxlabel("Lead over the untrained model (nDCG@6, 95% interval). The dashed line is no change.",
                  color=GREY, fontsize=9)
    fig.suptitle("The methods that gain most on familiar questions lose on new ones (one run each)",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(ROOT / "figures/methods_seed0.png")


if __name__ == "__main__":
    main()
