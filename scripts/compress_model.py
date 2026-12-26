#!/usr/bin/env python3
"""Save an 8-bit copy of a trained student.

  python scripts/compress_model.py --model runs/core/offline_kd-seed0/model --out runs/small/offline_kd-seed0

The copy works anywhere a student does: score_model.py, measure_speed.py and serve.py.
Score it again before using it, because rounding can change rankings.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.compress import compress, report, save
from distillrank.scorers import StudentScorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder of a trained student")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    student = StudentScorer(args.model, device="cpu")
    save(compress(student.model), student.tok, args.out)
    print(report(args.model, args.out))


if __name__ == "__main__":
    main()
