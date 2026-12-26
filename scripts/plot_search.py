#!/usr/bin/env python3
"""Draw search scores (BM25 top 100, reranked) for both student sizes."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, GREY = "#191919", "#666666"
SIZES = [("1b", "1B student", "#257de0", "o"), ("0.4b", "0.4B student", "#eb6834", "D")]
METHODS = [("untrained", "Untrained"), ("offline_kd", "Offline distillation"),
           ("on_policy_grpo", "On-policy GRPO"), ("off_policy_grpo", "Off-policy GRPO"), ("sft", "SFT")]
TESTS = [("dl19", "TREC DL 2019"), ("dl20", "TREC DL 2020"),
         ("nq", "Natural Questions"), ("hotpotqa", "HotpotQA")]


def main():
    # Off-policy uses its float32 rows, which come last in the file.
    with open(ROOT / "results/search_three_seeds.csv") as f:
        rows = {(r["size"], r["method"]): r for r in csv.DictReader(f)}
    with open(ROOT / "results/search_baselines.csv") as f:
        bm25 = {r["test"]: float(r["bm25"]) for r in csv.DictReader(f) if r["bm25"]}
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.7), dpi=200, sharey=True, sharex=True)
    for ax, (test, title) in zip(axes, TESTS):
        ax.axvline(bm25[test], color=GREY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0)
        for (size, label, color, marker), shift in zip(SIZES, (-0.13, 0.13)):
            points = [(float(rows[size, m][test]), y + shift) for y, (m, _) in enumerate(METHODS)
                      if (size, m) in rows]
            ax.plot(*zip(*points), marker, linestyle="none", color=color, markersize=8,
                    markeredgecolor="white", markeredgewidth=1.2, label=label)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_yticks(range(len(METHODS)), [name for _, name in METHODS])
        ax.set_xlim(0.27, 0.80)
        ax.set_ylim(len(METHODS) - 0.5, -0.5)
        ax.tick_params(length=0, colors=GREY)
        ax.tick_params(axis="y", colors=INK)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False,
               fontsize=9, bbox_to_anchor=(0.995, 0.93))
    fig.supxlabel("nDCG@10, average of three seeds. The dashed line is keyword search. SFT was trained at 1B only.",
                  color=GREY, fontsize=9)
    fig.suptitle("In search, on-policy GRPO never clearly beats copying the teacher, and off-policy GRPO does worst",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ROOT / "figures/search_three_seeds.png")


if __name__ == "__main__":
    main()
