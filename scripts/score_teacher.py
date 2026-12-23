#!/usr/bin/env python3
"""Score every training candidate once with the teacher and save the result.

Safe to stop and restart: finished questions are kept.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import full_query, load_jsonl
from distillrank.scorers import TeacherScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="zeroentropy/zerank-2")
    ap.add_argument("--truncation", choices=["paper", "doc"], default="paper")
    ap.add_argument("--input", default=str(ROOT / "data/train-val-set/train.jsonl"))
    ap.add_argument("--output", default=str(ROOT / "runs/teacher/train.jsonl"))
    ap.add_argument("--chunk", type=int, default=512, help="questions saved at a time")
    args = ap.parse_args()

    rows = load_jsonl(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Keep complete lines only: a crash can leave a partial last line.
    lines = out.read_text().splitlines(keepends=True) if out.exists() else []
    lines = [line for line in lines if line.endswith("\n")]
    out.write_text("".join(lines))
    done = len(lines)
    teacher = TeacherScorer(args.model, truncation=args.truncation)
    start, pairs = time.time(), 0
    for begin in range(done, len(rows), args.chunk):
        part = rows[begin : begin + args.chunk]
        docs = [str(c.get("text") or "") for r in part for c in r["candidates"]]
        queries = [full_query(r) for r in part for _ in r["candidates"]]
        flat = iter(teacher.score(queries, docs))
        with open(out, "a") as f:
            f.writelines(json.dumps([next(flat) for _ in r["candidates"]]) + "\n" for r in part)
        pairs += len(docs)
        print(f"{begin + len(part)}/{len(rows)} questions, "
              f"{pairs / (time.time() - start):.1f} pairs/s", flush=True)


if __name__ == "__main__":
    main()
