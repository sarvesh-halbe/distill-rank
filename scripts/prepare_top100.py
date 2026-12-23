#!/usr/bin/env python3
"""Find BM25's top 100 passages for TREC DL, Natural Questions and HotpotQA.

Runs on the CPU, in its own environment (Pyserini needs Java 21):
  pip install -r requirements-search.txt

NQ and HotpotQA use their BEIR versions, matched by question text to the
original datasets, which hold the answers.
"""
import argparse
import json
import math
import random
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# name: (index, topics, qrels, questions to keep, published BM25 nDCG@10)
SETS = {
    "dl19": ("msmarco-v1-passage", "dl19-passage", "dl19-passage", 0, 0.5058),
    "dl20": ("msmarco-v1-passage", "dl20", "dl20-passage", 0, 0.4796),
    "nq": ("beir-v1.0.0-nq.flat", "beir-v1.0.0-nq-test", "beir-v1.0.0-nq-test", 500, None),
    "hotpotqa": ("beir-v1.0.0-hotpotqa.flat", "beir-v1.0.0-hotpotqa-test",
                 "beir-v1.0.0-hotpotqa-test", 500, None),
}


def clean(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def ndcg10(ranked, labels):
    """nDCG@10 with gain = label, as trec_eval and the published scores use."""
    def dcg(values):
        return sum(v / math.log2(i + 2) for i, v in enumerate(values[:10]))
    ideal = dcg(sorted(labels.values(), reverse=True))
    return dcg([labels.get(d, 0) for d in ranked]) / ideal if ideal else 0.0


def load_answers(name):
    from datasets import load_dataset

    if name == "nq":
        rows = load_dataset("google-research-datasets/nq_open", split="validation")
        return {clean(r["question"]): list(r["answer"]) for r in rows}
    rows = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="validation")
    return {clean(r["question"]): [r["answer"]] for r in rows}


def passage(raw):
    doc = json.loads(raw)
    title = (doc.get("title") or "").strip()
    body = (doc.get("text") or doc.get("contents") or "").strip()
    return f"{title}\n{body}".strip()


def main():
    from pyserini.search import get_qrels, get_topics
    from pyserini.search.lucene import LuceneSearcher

    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS))
    ap.add_argument("--out", default=str(ROOT / "data/top100"))
    ap.add_argument("--min-free-gb", type=float, default=60)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.sets:
        index, topics, qrels_name, keep, published = SETS[name]
        free = shutil.disk_usage(Path.home()).free / 1e9
        if free < args.min_free_gb + 15:
            raise SystemExit(f"only {free:.0f} GB free, stopping before {name}")
        searcher = LuceneSearcher.from_prebuilt_index(index)
        searcher.set_bm25(0.9, 0.4)
        qrels = {str(q): {str(d): int(v) for d, v in docs.items()}
                 for q, docs in get_qrels(qrels_name).items()}
        questions = {str(q): t["title"] for q, t in get_topics(topics).items() if str(q) in qrels}
        report = {"set": name, "judged_questions": len(questions)}
        answers = {}
        if keep:
            answers = load_answers(name)
            questions = {q: t for q, t in questions.items() if clean(t) in answers}
            report["with_answers"] = len(questions)
            chosen = random.Random(0).sample(sorted(questions), min(keep, len(questions)))
            questions = {q: questions[q] for q in chosen}
        scores, found = [], []
        with open(out / f"{name}.jsonl", "w") as f:
            for q, text in questions.items():
                hits = searcher.search(text, k=100)
                ranked = [h.docid for h in hits]
                scores.append(ndcg10(ranked, qrels[q]))
                found.append(any(qrels[q].get(d, 0) > 0 for d in ranked))
                f.write(json.dumps({
                    "id": q, "dataset": name, "query": text, "answers": answers.get(clean(text), []),
                    "qrels": qrels[q],
                    "candidates": [{"id": d, "text": passage(searcher.doc(d).raw()),
                                    "label": qrels[q].get(d, 0)} for d in ranked]}) + "\n")
        report.update(kept=len(scores), bm25_ndcg10=round(sum(scores) / len(scores), 4),
                      published=published, relevant_passage_in_top100=round(sum(found) / len(found), 4))
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
