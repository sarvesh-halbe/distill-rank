#!/usr/bin/env python3
"""Score every training candidate once with the teacher and save the result.

The questions used by the main comparison are scored first. Each saved line is
[row number, scores]. Safe to stop and restart: finished questions are kept.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import full_query, load_jsonl, pick_subset
from distillrank.scorers import TeacherScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="zeroentropy/zerank-2")
    ap.add_argument("--truncation", choices=["paper", "doc"], default="paper")
    ap.add_argument("--input", default=str(ROOT / "data/train-val-set/train.jsonl"))
    ap.add_argument("--output", default=str(ROOT / "runs/teacher/train.jsonl"))
    ap.add_argument("--first", type=int, default=30000, help="size of the main comparison's sample")
    ap.add_argument("--first-only", action="store_true")
    ap.add_argument("--chunk", type=int, default=512, help="questions saved at a time")
    args = ap.parse_args()

    rows = load_jsonl(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep complete lines only: a crash can leave a partial last line.
    lines = out.read_text().splitlines(keepends=True) if out.exists() else []
    lines = [line for line in lines if line.endswith("\n")]
    out.write_text("".join(lines))
    done = {json.loads(line)[0] for line in lines}
    todo = pick_subset(rows, args.first)
    if not args.first_only:
        early = set(todo)
        todo += [i for i in range(len(rows)) if i not in early]
    todo = [i for i in todo if i not in done]
    teacher = TeacherScorer(args.model, truncation=args.truncation)
    start, pairs = time.time(), 0
    for begin in range(0, len(todo), args.chunk):
        ids = todo[begin : begin + args.chunk]
        part = [rows[i] for i in ids]
        docs = [str(c.get("text") or "") for r in part for c in r["candidates"]]
        queries = [full_query(r) for r in part for _ in r["candidates"]]
        flat = iter(teacher.score(queries, docs))
        with open(out, "a") as f:
            f.writelines(json.dumps([i, [next(flat) for _ in r["candidates"]]]) + "\n"
                         for i, r in zip(ids, part))
        pairs += len(docs)
        print(f"{begin + len(part)}/{len(todo)} questions, "
              f"{pairs / (time.time() - start):.1f} pairs/s", flush=True)


if __name__ == "__main__":
    main()
