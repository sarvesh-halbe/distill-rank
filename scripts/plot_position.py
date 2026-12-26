#!/usr/bin/env python3
"""Plot how answer quality changes when the right passage moves down the top 5."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, GREY, BLUE = "#191919", "#666666", "#257de0"


def main():
    with open(ROOT / "results/rag_position.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["place"] != "1"]
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    ax.axvline(0, color=GREY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0)
    for y, row in enumerate(rows):
        change = float(row["difference"])
        ax.plot([float(row["ci_low"]), float(row["ci_high"])], [y, y], color=BLUE, linewidth=2)
        ax.plot(change, y, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(f"{change:.3f}", (change, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", color=INK, fontsize=9)
    names = ["Removed" if r["place"] == "removed" else f"Place {r['place']}" for r in rows]
    ax.set_yticks(range(len(rows)), names)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(-0.3, 0.02)
    ax.set_xlabel("Change in answer quality (F1) compared with place 1, with 95% interval", color=GREY)
    ax.tick_params(length=0, colors=GREY)
    ax.tick_params(axis="y", colors=INK)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle("Answers are best when the right passage comes first",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/rag_position.png")


if __name__ == "__main__":
    main()
