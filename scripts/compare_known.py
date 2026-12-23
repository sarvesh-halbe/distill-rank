#!/usr/bin/env python3
"""Compare our scores with the numbers printed in the paper."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The paper gives no MAIR-11 score for public ZeRank-2.
PAPER = {"base-1b": {"validation": 0.6972, "mair11": 0.7119},
         "paper-1b": {"validation": 0.7624, "mair11": 0.7670},
         "zerank-2": {"validation": 0.7222}}
LIMIT = 0.005

ok = True
print(f"{'model':10} {'set':11} {'paper':>7} {'ours':>7} {'gap':>8}")
for name, targets in PAPER.items():
    path = ROOT / "runs" / "scores" / f"{name}.json"
    if not path.exists():
        print(f"{name:10} not scored yet")
        ok = False
        continue
    report = json.loads(path.read_text())
    if report["limit"]:
        print(f"{name:10} scored on a sample only, not comparable")
        ok = False
        continue
    for split, paper in targets.items():
        ours = report[split]["ndcg@6"]
        good = abs(ours - paper) <= LIMIT
        ok &= good
        print(f"{name:10} {split:11} {paper:7.4f} {ours:7.4f} {ours - paper:+8.4f} {'ok' if good else 'MISS'}")
sys.exit(0 if ok else 1)
