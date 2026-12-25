#!/usr/bin/env python3
"""Draw main-test scores for the 1B and 0.4B students, before and after training."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, GREY = "#257de0", "#191919", "#666666"
METHODS = [("offline_kd", "Offline distillation"), ("on_policy_grpo", "On-policy GRPO"),
           ("off_policy_grpo", "Off-policy GRPO")]
BM25, TEACHER = 0.464, 0.552


def read(name):
    with open(ROOT / "results" / name) as f:
        return list(csv.DictReader(f))


def seeds_of(rows, method, column):
    return [float(r[column]) for r in rows if r["method"] == method]


def main():
    big, big_fp32, small = read("methods_seeds.csv"), read("fp32_seeds.csv"), read("student_0.4b.csv")
    sizes = []
    for title, untrained, rows, fp32 in [("1B student", 0.4519, big, big_fp32),
                                         ("0.4B student", 0.3351, small, small)]:
        scores = {m: seeds_of(rows, m, "mair11_hard") for m, _ in METHODS}
        scores["off_policy_grpo"] = seeds_of(fp32, "off_policy_grpo", "mair11_hard_fp32")
        sizes.append((title, untrained, scores))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), dpi=200, sharey=True, sharex=True)
    for ax, (title, untrained, scores) in zip(axes, sizes):
        for value, name in [(BM25, "keyword\nsearch"), (TEACHER, "4B\nteacher")]:
            ax.axvline(value, color=GREY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0)
            ax.text(value, -0.55, name, ha="center", va="bottom", color=GREY, fontsize=8)
        for y, (method, _) in enumerate(METHODS):
            assert len(scores[method]) == 3
            mean = sum(scores[method]) / 3
            ax.plot([untrained, mean], [y, y], color=BLUE, linewidth=2)
            ax.plot(untrained, y, "o", color="white", markersize=8, markeredgecolor=GREY, markeredgewidth=1.5)
            ax.plot(mean, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(mean, y + 0.32, f"{mean:.3f}", ha="center", va="center", color=INK, fontsize=9)
        ax.set_title(f"{title} (untrained: {untrained:.3f})", loc="left", color=INK, fontsize=10, pad=26)
        ax.set_yticks(range(len(METHODS)), [name for _, name in METHODS])
        ax.set_xlim(0.31, 0.58)
        ax.set_ylim(len(METHODS) - 0.45, -0.5)
        ax.tick_params(length=0, colors=GREY)
        ax.tick_params(axis="y", colors=INK)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.supxlabel("Harder MAIR-11 (nDCG@6). Open circle: before training. Blue: average of three seeds after training.",
                  color=GREY, fontsize=9)
    fig.suptitle("Trained by copying the teacher, the 0.4B student nearly catches the 1B",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(ROOT / "figures/student_sizes.png")


if __name__ == "__main__":
    main()
