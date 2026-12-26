#!/usr/bin/env python3
"""Send real questions to a running service and print how long they took.

  python scripts/serve.py --model runs/core/offline_kd-seed0/model   (in another terminal)
  python scripts/send_requests.py --passages 10 100

Times are measured by the caller, so they include the trip through the service.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import full_query, load_jsonl


def send(client, rows, count):
    """One request per row, one after another. Returns the waits in milliseconds."""
    waits = []
    for row in rows:
        passages = [c["text"] for c in row["candidates"][:count] if (c.get("text") or "").strip()]
        body = {"question": full_query(row), "passages": passages, "top_k": 5}
        start = time.perf_counter()
        client.post("/rerank", json=body).raise_for_status()
        waits.append((time.perf_counter() - start) * 1000)
    return waits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--data", default=str(ROOT / "data/top100/nq.jsonl"))
    ap.add_argument("--questions", type=int, default=100)
    ap.add_argument("--passages", nargs="+", type=int, default=[10, 100])
    ap.add_argument("--out", default=str(ROOT / "runs/serve/requests-summary.json"))
    args = ap.parse_args()

    rows = load_jsonl(args.data)[: args.questions]
    with httpx.Client(base_url=args.url, timeout=120) as client:
        report = {"model": client.get("/health").json()["model"], "requests": len(rows)}
        for count in args.passages:
            waits = send(client, rows, count)
            report[str(count)] = {"p50_ms": round(float(np.percentile(waits, 50)), 1),
                                  "p95_ms": round(float(np.percentile(waits, 95)), 1)}
        report["service_stats"] = client.get("/stats").json()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
