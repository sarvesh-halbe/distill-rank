#!/usr/bin/env python3
"""Draw each method's lead over the untrained model, with all three seeds."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, GREY = "#257de0", "#191919", "#666666"
METHODS = [("sft", "SFT"), ("off_policy_grpo", "Off-policy GRPO"),
           ("on_policy_grpo", "On-policy GRPO"), ("offline_kd", "Offline distillation")]
TESTS = [("validation", "Validation: familiar questions", 0.6974),
         ("mair11_hard", "Harder MAIR-11: new kinds of questions", 0.4519)]


def read(name):
    with open(ROOT / "results" / name) as f:
        return list(csv.DictReader(f))


def main():
    # The float32 row comes last in the file, so off-policy uses it on the main test.
    leads = {(r["method"], r["test"]): r for r in read("methods_vs_untrained.csv")}
    seeds = {}
    for r in read("methods_seeds.csv"):
        for test, _, _ in TESTS:
            seeds.setdefault((r["method"], test), []).append(float(r[test]))
    seeds["off_policy_grpo", "mair11_hard"] = [
        float(r["mair11_hard_fp32"]) for r in read("fp32_seeds.csv") if r["method"] == "off_policy_grpo"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=200, sharey=True, sharex=True)
    for ax, (test, title, untrained) in zip(axes, TESTS):
        for y, (method, _) in enumerate(METHODS):
            r = leads[method, test]
            lead, low, high = (float(r[k]) for k in ("lead", "ci_low", "ci_high"))
            assert len(seeds[method, test]) == 3
            ax.plot([low, high], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.plot(lead, y, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.5)
            ax.plot([s - untrained for s in seeds[method, test]], [y + 0.25] * 3, "o",
                    color="white", markersize=5, markeredgecolor=INK, markeredgewidth=1)
            ax.text(lead, y - 0.2, f"{lead:+.3f}", ha="center", color=INK, fontsize=9)
        ax.axvline(0, color=GREY, linewidth=1.5, linestyle=(0, (4, 3)), zorder=0)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_yticks(range(len(METHODS)), [name for _, name in METHODS])
        ax.set_xticks([-0.05, 0, 0.05, 0.10], ["-0.05", "0", "+0.05", "+0.10"])
        ax.set_xlim(-0.08, 0.14)
        ax.set_ylim(len(METHODS) - 0.4, -0.55)
        ax.tick_params(length=0, colors=GREY)
        ax.tick_params(axis="y", colors=INK)
        ax.grid(axis="x", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
    fig.supxlabel("Lead over the untrained model (nDCG@6). Blue: average of three seeds with its 95% interval.\n"
                  "Small circles: each seed. Dashed line: no change.", color=GREY, fontsize=9)
    fig.suptitle("Only copying the teacher and on-policy GRPO help on new kinds of questions",
                 x=0.02, ha="left", color=INK, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(ROOT / "figures/methods_three_seeds.png")


if __name__ == "__main__":
    main()
