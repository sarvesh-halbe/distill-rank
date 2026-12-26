#!/usr/bin/env python3
"""Does the place of the right passage change the LLM's answer?

  python scripts/rag_position.py --llm MODEL --scores-of zerank-2-doc

It uses Natural Questions where the reranker's top 5 holds exactly one right
passage. That passage moves from place 1 to place 5, and the other four keep
their order. "removed" drops it, to check that the passage matters at all.

Written down before running: we expect little difference between the places,
because five short passages are easy to read. A place matters if the interval
of its difference from place 1 leaves out 0.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import load_jsonl
from distillrank.rag import top_passages
from scripts.rag_answer import Answerer, answer_all, grade, load_scores


def place_conditions(rows, scores, k=5):
    """Keep questions with one right passage in the top k, and move it around."""
    kept, picks = [], {f"place_{p}": [] for p in range(1, k + 1)}
    picks["removed"] = []
    for row, s in zip(rows, scores, strict=True):
        top = top_passages(row, s, k)
        right = [i for i in top if float(row["candidates"][i]["label"]) > 0]
        if len(top) < k or len(right) != 1:
            continue
        others = [i for i in top if i != right[0]]
        kept.append(row)
        for p in range(k):
            picks[f"place_{p + 1}"].append(others[:p] + right + others[p:])
        picks["removed"].append(others)
    return kept, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--scores-of", required=True, help="name of the teacher in runs/scores")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--scores", default=str(ROOT / "runs/scores"))
    ap.add_argument("--out", default=str(ROOT / "runs/rag-position"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, picks = place_conditions(load_jsonl(f"{args.data}/top100/nq.jsonl"),
                                   load_scores(f"{args.scores}/{args.scores_of}.nq.jsonl"))
    if not rows:
        raise SystemExit("no question has exactly one right passage in the top 5")
    answers, _ = answer_all(rows, picks, Answerer(args.llm), out / "answers.jsonl",
                            args.batch_size, args.llm)
    report = {"llm": args.llm, "reranker": args.scores_of, "questions": len(rows),
              "conditions": grade(rows, answers, baseline="place_1")}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
