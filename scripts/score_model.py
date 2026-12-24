#!/usr/bin/env python3
"""Score one model on the test sets and save every score.

validation, mair11: the paper's released sets.
mair11-hard: MAIR-11 with wrong passages from BM25's top 30.
dl19, dl20, nq, hotpotqa: BM25's top 100, from prepare_top100.py.

Running it again with other --sets adds them to the same report.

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
from distillrank.data import build_hard_mair, full_query, load_jsonl, load_mair
from distillrank.metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, ndcg_ties_averaged, rank_order
from distillrank.scorers import QwenScorer, StudentScorer, TeacherScorer


PAPER_SETS = ["validation", "mair11"]
TOP100_SETS = ["dl19", "dl20", "nq", "hotpotqa"]


def load_set(name, data):
    if name == "validation":
        return load_jsonl(f"{data}/train-val-set/val.jsonl")
    if name == "mair11":
        return load_mair(f"{data}/MAIR_OOD")
    if name == "mair11-hard":
        return build_hard_mair(f"{data}/MAIR_OOD")
    return load_jsonl(f"{data}/top100/{name}.jsonl")


def summarize_search(rows, scores, k, gain):
    """Scores for sets whose passages are listed in BM25 order."""
    model, averaged, bm25, found, by_source, tied = [], [], [], [], defaultdict(list), 0
    for row, s in zip(rows, scores):
        labels = [float(c["label"]) for c in row["candidates"]]
        ideal = row.get("ideal_labels") or list(row.get("qrels", {}).values())
        model.append(ndcg_at_k(rank_order(s), labels, k, ideal, gain))
        averaged.append(ndcg_ties_averaged(s, labels, k, ideal, gain))
        tied += len(set(s)) < len(s)
        bm25.append(ndcg_at_k(range(len(labels)), labels, k, ideal, gain))
        found.append(any(x > 0 for x in labels))
        by_source[row["dataset"]].append(model[-1])
    mean, low, high = bootstrap_ci(model)
    fair, fair_low, fair_high = bootstrap_ci(averaged)
    return {"questions": len(rows), f"ndcg@{k}": mean, "ci95": [low, high], "gain": gain,
            f"ndcg@{k}_ties_averaged": fair, "ties_averaged_ci95": [fair_low, fair_high],
            "questions_with_ties": tied,
            f"bm25_ndcg@{k}": sum(bm25) / len(bm25),
            "relevant_passage_in_pool": sum(found) / len(found),
            "by_source": {n: sum(v) / len(v) for n, v in sorted(by_source.items())}}


def summarize(rows, scores):
    first, last, averaged, mrr, by_source, tied = [], [], [], [], defaultdict(list), 0
    for row, s in zip(rows, scores):
        labels = [float(c.get("label") or 0) for c in row["candidates"]]
        order = rank_order(s)
        first.append(ndcg_at_k(order, labels))
        last.append(ndcg_at_k(rank_order(s, "last"), labels))
        averaged.append(ndcg_ties_averaged(s, labels))
        mrr.append(mrr_at_k(order, labels))
        by_source[row["dataset"]].append(first[-1])
        tied += len(set(s)) < len(s)
    mean, low, high = bootstrap_ci(first)
    fair, fair_low, fair_high = bootstrap_ci(averaged)
    return {"questions": len(rows), "ndcg@6": mean, "ci95": [low, high],
            "mrr@6": sum(mrr) / len(mrr),
            "ndcg@6_ties_averaged": fair, "ties_averaged_ci95": [fair_low, fair_high],
            "ndcg@6_ties_reversed": sum(last) / len(last),
            "questions_with_ties": tied,
            "by_source": {k: sum(v) / len(v) for k, v in sorted(by_source.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["student", "teacher", "qwen"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--truncation", choices=["paper", "doc"], default="paper")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16",
                    help="number format for scoring a student; fp32 leaves far fewer ties")
    ap.add_argument("--hide-question", action="store_true",
                    help="score passages alone, to test whether their style gives the answer away")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "scores"))
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=0, help="questions per set, for a quick test")
    ap.add_argument("--sets", nargs="+", default=PAPER_SETS,
                    choices=PAPER_SETS + ["mair11-hard"] + TOP100_SETS)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup = {"model": args.model, "limit": args.limit}
    if args.kind == "teacher":
        setup["truncation"] = args.truncation
    if args.dtype != "bf16":
        if args.kind != "student":
            raise SystemExit("--dtype fp32 is for students only")
        setup["dtype"] = args.dtype
    if args.hide_question:
        setup["hide_question"] = True
    report, path = dict(setup), out / f"{args.name}.json"
    if path.exists():
        report = json.loads(path.read_text())
        if report.get("dtype", "bf16") != args.dtype:
            raise SystemExit(f"{path} was scored in another number format, use another --name")
        if report.get("hide_question", False) != args.hide_question:
            raise SystemExit(f"{path} differs in --hide-question, use another --name")
        if any(report.get(k) != v for k, v in setup.items()):
            raise SystemExit(f"{path} was made with other settings, use another --name")
    sets = {name: load_set(name, args.data) for name in args.sets}
    if args.kind == "teacher":
        scorer = TeacherScorer(args.model, truncation=args.truncation)
    else:
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
        scorer = {"student": StudentScorer, "qwen": QwenScorer}[args.kind](args.model, dtype=dtype)
    for name, rows in sets.items():
        rows = rows[: args.limit] if args.limit else rows
        queries = ["" if args.hide_question else full_query(r) for r in rows for _ in r["candidates"]]
        docs = [str(c.get("text") or "") for r in rows for c in r["candidates"]]
        start = time.time()
        flat = iter(scorer.score(queries, docs, args.max_tokens))
        seconds = time.time() - start
        scores = [[next(flat) for _ in r["candidates"]] for r in rows]
        if name in PAPER_SETS:
            report[name] = summarize(rows, scores)
        elif name == "mair11-hard":
            report[name] = summarize_search(rows, scores, 6, "exp")
        else:
            report[name] = summarize_search(rows, scores, 10, "linear")
        report[name]["pairs_per_second"] = len(docs) / seconds
        with open(out / f"{args.name}.{name}.jsonl", "w") as f:
            f.writelines(json.dumps(s) + "\n" for s in scores)
    if torch.cuda.is_available():
        report["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
