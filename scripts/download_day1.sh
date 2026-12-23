#!/usr/bin/env bash
# Download the paper's data and the three models needed for the first check.
set -euo pipefail
cd "$(dirname "$0")/.."
hf download anonymousauthor01/emnlp-2026-ifr-train-val-set --repo-type dataset --local-dir data/train-val-set
hf download anonymousauthor01/emnlp-2026-ifr-mair-ood --repo-type dataset --local-dir data/MAIR_OOD
hf download nvidia/llama-nemotron-rerank-1b-v2
hf download anonymousauthor01/instruction_following_reranker
hf download zeroentropy/zerank-2
wc -l data/train-val-set/train.jsonl data/train-val-set/val.jsonl
echo "expected: 88755 train, 9861 val"
