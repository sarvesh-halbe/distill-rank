#!/usr/bin/env python3
"""Serve one trained reranker with a demo page and a timing log.

  python scripts/serve.py --model runs/core/offline_kd-seed0/model
  then open http://127.0.0.1:8000

It listens on this machine only. To reach it from a laptop, forward the port:
  ssh -L 8000:127.0.0.1:8000 USER@MACHINE
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", help="name shown on the page, the model path by default")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log", default=str(ROOT / "runs/serve/requests.jsonl"))
    args = ap.parse_args()

    import torch
    import uvicorn

    from distillrank.scorers import StudentScorer
    from distillrank.service import create_app

    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    scorer = StudentScorer(args.model, device=args.device, dtype=dtype)
    scorer.score(["warm up"], ["The first request is slow, so it happens here and is not logged."])
    uvicorn.run(create_app(scorer, args.name or args.model, args.log), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
