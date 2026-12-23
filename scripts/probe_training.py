#!/usr/bin/env python3
"""Measure training speed and peak memory for the 1B student.

The targets are random numbers, so this says nothing about quality.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import full_query, load_jsonl
from distillrank.optim import HostAdamW
from distillrank.scorers import StudentScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nvidia/llama-nemotron-rerank-1b-v2")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--questions", type=int, default=64, help="questions per optimizer step")
    ap.add_argument("--optimizer", choices=["host", "gpu"], default="host")
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data"))
    args = ap.parse_args()

    random.seed(0)
    rows = load_jsonl(f"{args.data}/train-val-set/train.jsonl")
    student = StudentScorer(args.model)
    student.model.train()
    if args.checkpointing:
        student.model.gradient_checkpointing_enable()
    opt = (HostAdamW(student.model.parameters(), lr=2e-6) if args.optimizer == "host"
           else torch.optim.AdamW(student.model.parameters(), lr=2e-6))
    warmup = min(5, args.steps - 1)
    pairs, start = 0, None
    for step in range(args.steps):
        if step == warmup:
            torch.cuda.synchronize()
            pairs, start = 0, time.time()
        for row in random.sample(rows, args.questions):
            docs = [str(c.get("text") or "") for c in row["candidates"]]
            inputs = student.collate(student.encode([full_query(row)] * len(docs), docs))
            logp = F.log_softmax(student.logits(inputs).float(), dim=-1)
            target = torch.softmax(torch.randn_like(logp), dim=-1)
            (-(target * logp).sum() / args.questions).backward()
            pairs += len(docs)
        opt.step()
        opt.zero_grad()
    torch.cuda.synchronize()
    speed = pairs / (time.time() - start)
    print(json.dumps({"optimizer": args.optimizer, "checkpointing": args.checkpointing,
                      "pairs_per_second": round(speed, 1),
                      "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                      "hours_for_30k_questions": round(30000 * 7.5 / speed / 3600, 2)}, indent=2))


if __name__ == "__main__":
    main()
