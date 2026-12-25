#!/usr/bin/env python3
"""Measure how long one question takes, for several numbers of passages.

Questions run one at a time, as they would for a live search. Text processing
and the model are both timed. Run it with nothing else on the machine.

  python scripts/measure_speed.py --kind student --model runs/core/offline_kd-seed0/model --name 1b
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import full_query, load_jsonl
from distillrank.scorers import QwenScorer, StudentScorer, TeacherScorer


def measure(scorer, rows, counts, warmup, sync=lambda: None):
    report = {}
    for n in counts:
        times = []
        for step, row in enumerate(rows[:warmup] + rows):
            docs = [str(c.get("text") or "") for c in row["candidates"][:n]]
            if len(docs) < n:
                continue
            sync()
            start = time.perf_counter()
            scorer.score([full_query(row)] * n, docs)
            sync()
            if step >= warmup:
                times.append((time.perf_counter() - start) * 1000)
        if not times:
            raise SystemExit(f"no question has {n} passages")
        report[str(n)] = {"questions": len(times), "p50_ms": float(np.percentile(times, 50)),
                          "p95_ms": float(np.percentile(times, 95)),
                          "passages_per_second": n * len(times) / (sum(times) / 1000)}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["student", "teacher", "qwen"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--passages", nargs="+", type=int, default=[10, 25, 50, 100])
    ap.add_argument("--questions", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5, help="untimed questions before each count")
    ap.add_argument("--data", default=str(ROOT / "data/top100/nq.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "runs/speed"))
    args = ap.parse_args()

    rows = load_jsonl(args.data)[: args.questions]
    if args.kind == "teacher":
        scorer = TeacherScorer(args.model, truncation="doc")
    else:
        scorer = {"student": StudentScorer, "qwen": QwenScorer}[args.kind](args.model)
    torch.cuda.reset_peak_memory_stats()
    report = {"model": args.model, "gpu": torch.cuda.get_device_name(),
              "parameters": sum(p.numel() for p in scorer.model.parameters()),
              "by_passages": measure(scorer, rows, args.passages, args.warmup, torch.cuda.synchronize),
              "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
