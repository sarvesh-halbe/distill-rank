#!/usr/bin/env python3
"""Plot waiting time against passages, and quality against waiting time."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, GREY = "#191919", "#666666"
MODELS = {"0.4b": ("0.4B student", "#eb6834", "D"), "1b": ("1B student", "#257de0", "o"),
          "teacher": ("4B teacher", "#7a4fd0", "s")}


def read(name):
    with open(ROOT / "results" / name) as f:
        return list(csv.DictReader(f))


def main():
    speed = {r["model"]: r for r in read("speed.csv")}
    # Main test with ties averaged. Students use offline distillation, averaged over three seeds.
    quality = {"teacher": next(float(r["mair11_hard_averaged"]) for r in read("ties_seed0.csv")
                               if r["model"] == "zerank-2-doc")}
    for model, name in (("1b", "methods_seeds.csv"), ("0.4b", "student_0.4b.csv")):
        scores = [float(r["mair11_hard"]) for r in read(name) if r["method"] == "offline_kd"]
        quality[model] = sum(scores) / len(scores)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)
    for model, (label, color, marker) in MODELS.items():
        counts = [10, 25, 50, 100]
        waits = [float(speed[model][f"p50_{n}"]) for n in counts]
        style = dict(color=color, marker=marker, markersize=8, markeredgecolor="white", markeredgewidth=1.2)
        left.plot(counts, waits, linewidth=2, label=label, **style)
        right.plot(waits[-1], quality[model], linestyle="none", **style)
        right.annotate(label, (waits[-1], quality[model]), xytext=(9, -3), textcoords="offset points",
                       color=INK, fontsize=9)
    left.set_title("Waiting time", loc="left", color=INK, fontsize=10)
    left.set_xlabel("Passages to rank", color=GREY)
    left.set_ylabel("Seconds per question (median)", color=GREY)
    left.set_xticks([10, 25, 50, 100])
    left.set_ylim(0, 5)
    left.legend(frameon=False, fontsize=9, loc="upper left")
    right.set_title("Quality on the main test, against waiting time", loc="left", color=INK, fontsize=10)
    right.set_xlabel("Seconds per question (median, 100 passages)", color=GREY)
    right.set_ylabel("nDCG@6", color=GREY)
    right.set_xlim(0, 5.6)
    right.set_ylim(0.44, 0.58)
    for ax in (left, right):
        ax.grid(color="#e7e7e7", linewidth=0.8)
        ax.tick_params(length=0, colors=GREY)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.suptitle("The 1B student is 4 times faster than its teacher, and ranks somewhat worse",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/speed.png")


if __name__ == "__main__":
    main()
