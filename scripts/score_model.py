#!/usr/bin/env python3
"""Score one model on the paper's validation and MAIR-11 sets.

  python scripts/score_model.py --kind student --model nvidia/llama-nemotron-rerank-1b-v2 --name base-1b
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import full_query, load_jsonl, load_mair
from distillrank.metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, rank_order
from distillrank.scorers import StudentScorer, TeacherScorer


def summarize(rows, scores):
    first, last, mrr, by_source, tied = [], [], [], defaultdict(list), 0
    for row, s in zip(rows, scores):
        labels = [float(c.get("label") or 0) for c in row["candidates"]]
        order = rank_order(s)
        first.append(ndcg_at_k(order, labels))
        last.append(ndcg_at_k(rank_order(s, "last"), labels))
        mrr.append(mrr_at_k(order, labels))
        by_source[row["dataset"]].append(first[-1])
        tied += len(set(s)) < len(s)
    mean, low, high = bootstrap_ci(first)
    return {"questions": len(rows), "ndcg@6": mean, "ci95": [low, high],
            "mrr@6": sum(mrr) / len(mrr),
            "ndcg@6_ties_reversed": sum(last) / len(last),
            "questions_with_ties": tied,
            "by_source": {k: sum(v) / len(v) for k, v in sorted(by_source.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["student", "teacher"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--truncation", choices=["paper", "doc"], default="paper")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "scores"))
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=0, help="questions per set, for a quick test")
    args = ap.parse_args()

    sets = {"validation": load_jsonl(f"{args.data}/train-val-set/val.jsonl"),
            "mair11": load_mair(f"{args.data}/MAIR_OOD")}
    scorer = (StudentScorer(args.model) if args.kind == "student"
              else TeacherScorer(args.model, truncation=args.truncation))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"model": args.model, "limit": args.limit}
    if args.kind == "teacher":
        report["truncation"] = args.truncation
    for name, rows in sets.items():
        rows = rows[: args.limit] if args.limit else rows
        queries = [full_query(r) for r in rows for _ in r["candidates"]]
        docs = [str(c.get("text") or "") for r in rows for c in r["candidates"]]
        start = time.time()
        flat = iter(scorer.score(queries, docs, args.max_tokens))
        seconds = time.time() - start
        scores = [[next(flat) for _ in r["candidates"]] for r in rows]
        report[name] = summarize(rows, scores)
        report[name]["pairs_per_second"] = len(docs) / seconds
        with open(out / f"{args.name}.{name}.jsonl", "w") as f:
            f.writelines(json.dumps(s) + "\n" for s in scores)
    if torch.cuda.is_available():
        report["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (out / f"{args.name}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
