#!/usr/bin/env python3
"""Plot ranking quality against RAG answer quality for every reranker."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, GREY = "#191919", "#666666"
GROUPS = {"1b": ("1B students", "#257de0", "o"), "0.4b": ("0.4B students", "#eb6834", "D"),
          "4b": ("4B models", "#7a4fd0", "s")}
TESTS = [("nq", "Natural Questions"), ("hotpotqa", "HotpotQA")]
BASELINES = {("4b", "teacher"): "zerank-2-doc", ("4b", "qwen3_reranker"): "qwen3-4b", ("1b", "paper_model"): "paper-1b"}
LABELS = {"nq": {("4b", "teacher"): "Teacher", ("1b", "sft"): "SFT", ("1b", "off_policy_grpo"): "Off-policy"},
          "hotpotqa": {("4b", "teacher"): "Teacher", ("4b", "qwen3_reranker"): "Qwen3-4B"}}


def read(name):
    with open(ROOT / "results" / name) as f:
        return list(csv.DictReader(f))


def main():
    # Later rows win, so off-policy uses its float32 scores.
    ranking = {(r["size"], r["method"]): r for r in read("search_three_seeds.csv")}
    baselines = read("search_baselines.csv")
    rag = read("rag.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), dpi=200, sharey=True)
    for ax, (test, title) in zip(axes, TESTS):
        points = {}
        for row in rag:
            key = row["size"], row["reranker"]
            if key in ranking:
                points[key] = float(ranking[key][test]), float(row[f"{test}_f1"])
            elif key in BASELINES:
                score = [r["score"] for r in baselines if r["model"] == BASELINES[key] and r["test"] == test]
                points[key] = float(score[0]), float(row[f"{test}_f1"])
        answers = {r["reranker"]: float(r[f"{test}_f1"]) for r in rag if not r["size"]}
        bm25 = next(float(r["bm25"]) for r in baselines if r["test"] == test)
        for size, (label, color, marker) in GROUPS.items():
            ax.plot(*zip(*[p for (s, _), p in points.items() if s == size]), marker, linestyle="none",
                    color=color, markersize=8, markeredgecolor="white", markeredgewidth=1.2, label=label)
        ax.plot(bm25, answers["bm25"], "^", color=GREY, markersize=8, label="Keyword search")
        ax.axhline(answers["right_first"], color=GREY, linewidth=1.2, linestyle=(0, (4, 3)), zorder=0)
        ax.annotate("Right passages first", (0, answers["right_first"]), xycoords=("axes fraction", "data"),
                    xytext=(2, 4), textcoords="offset points", color=GREY, fontsize=8)
        for key, name in LABELS[test].items():
            ax.annotate(name, points[key], xytext=(8, -3), textcoords="offset points", color=INK, fontsize=8)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Ranking quality (nDCG@10)", color=GREY)
        ax.margins(x=0.15)
        ax.set_ylim(0.38, 0.58)
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.tick_params(length=0, colors=GREY)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("Answer quality (F1)", color=GREY)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.01, 0.93))
    fig.suptitle("Better ranking gives better answers on Natural Questions, but not on HotpotQA",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(ROOT / "figures/rag_answers.png")


if __name__ == "__main__":
    main()
