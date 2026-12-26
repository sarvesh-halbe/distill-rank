#!/usr/bin/env python3
"""Plot how much the 8-bit copies change each score."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, GREY = "#191919", "#666666"
SIZES = [("1b", "1B student", "#257de0", "o"), ("0.4b", "0.4B student", "#eb6834", "D")]
TESTS = [("mair11-hard", "Harder MAIR-11 (main test)"), ("mair11", "MAIR-11"), ("validation", "Validation"),
         ("dl19", "TREC DL 2019"), ("dl20", "TREC DL 2020"), ("nq", "Natural Questions"), ("hotpotqa", "HotpotQA")]


def main():
    with open(ROOT / "results/compressed.csv") as f:
        rows = {(r["size"], r["test"]): r for r in csv.DictReader(f)}
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=200)
    ax.axvline(0, color=GREY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0)
    for (size, label, color, marker), shift in zip(SIZES, (-0.15, 0.15)):
        for y, (test, _) in enumerate(TESTS):
            row = rows[size, test]
            ax.plot([float(row["ci_low"]), float(row["ci_high"])], [y + shift] * 2, color=color, linewidth=2)
            ax.plot(float(row["difference"]), y + shift, marker, color=color, markersize=8,
                    markeredgecolor="white", markeredgewidth=1.2, linestyle="none", label=label if y == 0 else None)
    ax.set_yticks(range(len(TESTS)), [name for _, name in TESTS])
    ax.set_ylim(len(TESTS) - 0.5, -0.5)
    ax.set_xlim(-0.02, 0.02)
    ax.set_xlabel("Change in nDCG after 8-bit compression (95% interval)", color=GREY)
    ax.tick_params(length=0, colors=GREY)
    ax.tick_params(axis="y", colors=INK)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle("Halving the file size changes no score by more than 0.002",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/compressed.png")


if __name__ == "__main__":
    main()
