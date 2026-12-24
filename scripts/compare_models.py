#!/usr/bin/env python3
"""Compare two models, or two methods over several seeds, question by question.

  python scripts/compare_models.py --a on_policy_grpo-s0-full --b on_policy_grpo-s0-bf16

Give several names after --a or --b to average seeds. The interval shows the
luck of the questions. The seed column shows the luck of the training runs.
Tied passages are averaged over every order. --ties listed keeps them in the
listed order, as the paper's code does.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.metrics import ndcg_at_k, ndcg_ties_averaged, paired_ci, rank_order
from scripts.score_model import PAPER_SETS, TOP100_SETS, load_set


def per_question(rows, scores, name, ties="averaged"):
    top100 = name in TOP100_SETS
    k, gain = (10, "linear") if top100 else (6, "exp")
    if len(rows) != len(scores):
        raise SystemExit(f"{name}: {len(scores)} saved questions, expected {len(rows)}")
    out = []
    for row, s in zip(rows, scores):
        if len(s) != len(row["candidates"]):
            raise SystemExit(f"{name}: a question has the wrong number of scores")
        labels = [float(c.get("label") or 0) for c in row["candidates"]]
        ideal = None if name in PAPER_SETS else (row.get("ideal_labels")
                                                 or list(row.get("qrels", {}).values()))
        if ties == "averaged":
            out.append(ndcg_ties_averaged(s, labels, k, ideal, gain))
        else:
            out.append(ndcg_at_k(rank_order(s), labels, k, ideal, gain))
    return out


def compare(rows, a, b, name, ties="averaged"):
    """a, b: one list of saved scores per seed."""
    a, b = (np.array([per_question(rows, s, name, ties) for s in side]) for side in (a, b))
    mean, low, high = paired_ci(a.mean(0), b.mean(0))
    report = {"a": a.mean(), "b": b.mean(), "a_minus_b": mean, "ci95": [low, high],
              "a_seeds": a.mean(1).tolist(), "b_seeds": b.mean(1).tolist()}
    sources = np.array([r["dataset"] for r in rows])
    report["a_minus_b_by_source"] = {s: float((a.mean(0) - b.mean(0))[sources == s].mean())
                                     for s in sorted(set(sources))}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--sets", nargs="+", default=["validation", "mair11", "mair11-hard"])
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--scores", default=str(ROOT / "runs/scores"))
    ap.add_argument("--ties", choices=["averaged", "listed"], default="averaged")
    args = ap.parse_args()

    def load(name, split):
        with open(Path(args.scores) / f"{name}.{split}.jsonl") as f:
            return [json.loads(line) for line in f]

    for split in args.sets:
        report = compare(load_set(split, args.data), [load(n, split) for n in args.a],
                         [load(n, split) for n in args.b], split, args.ties)
        print(json.dumps({"set": split, "ties": args.ties, **report}, indent=2))


if __name__ == "__main__":
    main()
