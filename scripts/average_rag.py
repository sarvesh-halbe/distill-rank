#!/usr/bin/env python3
"""Average RAG grades over seeds and compare two rerankers question by question.

  python scripts/average_rag.py --a offline_kd-s0 offline_kd-s1 offline_kd-s2 --b bm25

It reads the answers saved by rag_answer.py. Give several names after --a or --b
to average seeds. none, bm25 and right_first work as names too. The interval
shows the luck of the questions, not of the training runs.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.metrics import bootstrap_ci, paired_ci
from scripts.rag_answer import GRADES


def average(rows, names, grade):
    """One mean per question, and one per seed."""
    missing = [n for n in names if n not in rows[0]]
    if missing:
        raise SystemExit(f"no saved answers for {', '.join(missing)}")
    values = np.array([[grade(r[n], r["gold"]) for r in rows] for n in names])
    return values.mean(0), values.mean(1).tolist()


def compare(rows, a, b):
    report = {}
    for name, grade in GRADES.items():
        (x, x_seeds), (y, y_seeds) = average(rows, a, grade), average(rows, b, grade)
        (a_mean, *a_ci), (b_mean, *b_ci) = bootstrap_ci(x), bootstrap_ci(y)
        diff, *ci = paired_ci(x, y)
        report[name] = {"a": a_mean, "a_ci95": a_ci, "a_seeds": x_seeds,
                        "b": b_mean, "b_ci95": b_ci, "b_seeds": y_seeds,
                        "a_minus_b": diff, "ci95": ci}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True, help="names given to rag_answer.py")
    ap.add_argument("--b", nargs="+", default=["bm25"])
    ap.add_argument("--sets", nargs="+", default=["nq", "hotpotqa"])
    ap.add_argument("--rag", default=str(ROOT / "runs/rag"))
    args = ap.parse_args()
    for name in args.sets:
        with open(Path(args.rag) / f"given.{name}.jsonl") as f:
            rows = [json.loads(line) for line in f]
        print(json.dumps({"set": name, "questions": len(rows), **compare(rows, args.a, args.b)}, indent=2))


if __name__ == "__main__":
    main()
