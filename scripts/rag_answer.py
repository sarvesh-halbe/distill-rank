#!/usr/bin/env python3
"""Let one LLM answer from each reranker's top 5 passages, then grade it.

  python scripts/rag_answer.py --llm MODEL --rerankers base-1b zerank-2-doc --limit 20

Every run includes three fixed conditions:
  none         no passages, so only what the LLM already knows
  bm25         the first 5 passages from keyword search
  right_first  relevant passages first, the best any reranker could do
Rerankers that pick the same passages in the same order share one answer.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import load_jsonl
from distillrank.metrics import bootstrap_ci, paired_ci
from distillrank.rag import (SYSTEM, build_prompt, contains, exact_match, f1, right_first,
                             top_passages)

GRADES = {"exact_match": exact_match, "f1": f1, "contains": contains}


class Answerer:
    def __init__(self, name, device="cuda", max_new_tokens=24):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.device, self.max_new_tokens = torch, device, max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device).eval()

    def answer(self, prompts):
        chats = [self.tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for p in prompts]
        inputs = self.tok(chats, return_tensors="pt", padding=True,
                          add_special_tokens=False).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        new = out[:, inputs["input_ids"].shape[1]:]
        return [t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True)]


def load_scores(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def make_conditions(rows, saved, k):
    """name -> chosen passage indices for every question."""
    picks = {"none": [[] for _ in rows], "bm25": [top_passages(r, None, k) for r in rows],
             "right_first": [right_first(r, k) for r in rows]}
    for name, scores in saved.items():
        if len(scores) < len(rows):
            raise SystemExit(f"{name}: too few saved scores")
        if any(len(s) != len(r["candidates"]) for r, s in zip(rows, scores)):
            raise SystemExit(f"{name}: a question has the wrong number of scores")
        picks[name] = [top_passages(r, s, k) for r, s in zip(rows, scores)]
    return picks


def answer_all(rows, picks, answerer, cache_path, batch_size, llm):
    """Answer each distinct (question, passages) once. Saved answers are reused."""
    cache = {}
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                item = json.loads(line)
                cache[item["key"]] = item["answer"]
    jobs = {}
    for chosen in picks.values():
        for row, idx in zip(rows, chosen):
            passages = [row["candidates"][i] for i in idx]
            key = json.dumps([llm, row["id"], [p["id"] for p in passages]])
            if key not in cache:
                jobs[key] = build_prompt(row["query"], [p["text"] for p in passages])
    keys = sorted(jobs, key=lambda key: len(jobs[key]))
    with open(cache_path, "a") as f:
        for start in range(0, len(keys), batch_size):
            batch = keys[start:start + batch_size]
            for key, answer in zip(batch, answerer.answer([jobs[key] for key in batch])):
                cache[key] = answer
                f.write(json.dumps({"key": key, "answer": answer}) + "\n")
            f.flush()
    return {name: [cache[json.dumps([llm, row["id"], [row["candidates"][i]["id"] for i in idx]])]
                   for row, idx in zip(rows, chosen)] for name, chosen in picks.items()}, len(keys)


def grade(rows, answers, baseline="bm25"):
    grades = {name: {g: [fn(a, r["answers"]) for r, a in zip(rows, given)]
                     for g, fn in GRADES.items()} for name, given in answers.items()}
    report = {}
    for name, by_grade in grades.items():
        report[name] = {}
        for g, values in by_grade.items():
            mean, low, high = bootstrap_ci(values)
            lead, lead_low, lead_high = paired_ci(values, grades[baseline][g])
            report[name][g] = {"mean": mean, "ci95": [low, high],
                               f"minus_{baseline}": lead, "lead_ci95": [lead_low, lead_high]}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", required=True)
    ap.add_argument("--rerankers", nargs="*", default=[], help="names used in runs/scores")
    ap.add_argument("--sets", nargs="+", choices=["nq", "hotpotqa"], default=["nq", "hotpotqa"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="questions per set, for a quick test")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--scores", default=str(ROOT / "runs/scores"))
    ap.add_argument("--out", default=str(ROOT / "runs/rag"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    answerer = Answerer(args.llm)
    for name in args.sets:
        rows = load_jsonl(f"{args.data}/top100/{name}.jsonl")
        rows = rows[: args.limit] if args.limit else rows
        saved = {r: load_scores(f"{args.scores}/{r}.{name}.jsonl") for r in args.rerankers}
        picks = make_conditions(rows, saved, args.k)
        start = time.time()
        answers, new = answer_all(rows, picks, answerer, out / f"answers.{name}.jsonl",
                                  args.batch_size, args.llm)
        report = {"set": name, "llm": args.llm, "k": args.k, "questions": len(rows),
                  "new_answers": new, "seconds": time.time() - start,
                  "conditions": grade(rows, answers)}
        suffix = f".first{args.limit}" if args.limit else ""
        (out / f"report.{name}{suffix}.json").write_text(json.dumps(report, indent=2))
        with open(out / f"given.{name}{suffix}.jsonl", "w") as f:
            for i, row in enumerate(rows):
                f.write(json.dumps({"id": row["id"], "query": row["query"], "gold": row["answers"],
                                    **{c: a[i] for c, a in answers.items()}}) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
