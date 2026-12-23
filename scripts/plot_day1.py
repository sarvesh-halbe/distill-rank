#!/usr/bin/env python3
"""Draw the Day 1 figures from results/day1.csv."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, GREY = "#257de0", "#e8702a", "#191919", "#666666"
SCORES = {(r["model"], r["test"], r["source"]): float(r["ndcg6"])
          for r in csv.DictReader(open(ROOT / "results/day1.csv"))}


def paired_bars(rows, names, title, path):
    """rows: (label, first value, second value), drawn from top to bottom."""
    fig, ax = plt.subplots(figsize=(8, 1.6 + 0.75 * len(rows)), dpi=200)
    for shift, color, name, column in ((-0.17, BLUE, names[0], 1), (0.17, ORANGE, names[1], 2)):
        places = [i + shift for i in range(len(rows))]
        values = [r[column] for r in rows]
        ax.barh(places, values, height=0.3, color=color, label=name)
        for y, v in zip(places, values):
            ax.text(v + 0.01, y, f"{v:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("nDCG@6 (0 to 1, higher is better)", color=GREY)
    ax.tick_params(length=0, colors=GREY)
    ax.tick_params(axis="y", colors=INK)
    ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncols=2, frameon=False,
               bbox_to_anchor=(0.01, 0.0), fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.98))
    fig.savefig(path)
    plt.close(fig)


def main():
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    names = {"base-1b": "Original 1B", "paper-1b": "Paper's trained 1B"}
    tests = {"validation": "validation", "mair11": "MAIR-11"}
    paired_bars([(f"{names[m]}\n{tests[t]}", SCORES[m, t, "paper"], SCORES[m, t, "ours"])
                 for t in tests for m in names],
                ("Paper", "Ours"),
                "Validation matches the paper, MAIR-11 comes out much higher",
                out / "day1_paper_vs_ours.png")
    tests = {"validation": "Validation", "mair11": "MAIR-11", "litsearch": "LitSearch only"}
    paired_bars([(tests[t], SCORES["zerank-2", t, "ours"], SCORES["zerank-2-doc", t, "ours"])
                 for t in tests],
                ("End of prompt cut off (release)", "Passage shortened instead"),
                "Cutting off the end of the prompt breaks the teacher on long passages",
                out / "day1_teacher_truncation.png")


if __name__ == "__main__":
    main()
