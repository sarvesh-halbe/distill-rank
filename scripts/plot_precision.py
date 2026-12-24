#!/usr/bin/env python3
"""Draw full precision's lead over bf16 from results/precision.csv."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, GREY = "#257de0", "#191919", "#666666"
NAMES = {"validation": "Validation", "mair11": "MAIR-11, as released",
         "mair11-hard": "Harder MAIR-11 (main test)"}


def main():
    with open(ROOT / "results/precision.csv") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=200)
    for y, r in enumerate(rows):
        lead, low, high = (float(r[k]) for k in ("lead", "ci_low", "ci_high"))
        ax.plot([low, high], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
        ax.plot(lead, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(lead, y - 0.22, f"+{lead:.3f}", ha="center", color=INK, fontsize=9)
    ax.axvline(0, color=GREY, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(0.0005, len(rows) - 0.45, "0 = no difference", color=GREY, fontsize=9, va="center")
    ax.set_yticks(range(len(rows)), [NAMES[r["test"]] for r in rows], color=INK)
    ax.set_ylim(len(rows) - 0.3, -0.5)
    ax.set_xlim(-0.002, 0.034)
    ax.set_xlabel("Lead of full precision over bf16 (nDCG@6, with 95% interval)", color=GREY)
    ax.tick_params(length=0, colors=GREY)
    ax.tick_params(axis="y", colors=INK)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle("Full precision ranks better than bf16 on all three tests (one run each)",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(ROOT / "figures/precision.png")


if __name__ == "__main__":
    main()
