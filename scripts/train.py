#!/usr/bin/env python3
"""Train one student with one method and one seed.

  python scripts/train.py --method on_policy_grpo --seed 0
"""
import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import full_query, load_jsonl
from distillrank.losses import METHODS
from distillrank.optim import HostAdamW
from distillrank.scorers import StudentScorer


def pick_subset(rows, n, seed=0):
    """Row numbers of a fixed sample that keeps the paper's mix of sources."""
    if not n or n >= len(rows):
        return list(range(len(rows)))
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["dataset"]].append(i)
    rng = random.Random(seed)
    picked = []
    for name in sorted(groups):
        picked += rng.sample(groups[name], round(n * len(groups[name]) / len(rows)))
    return sorted(picked)


def lr_factor(step, total, warmup):
    if step < warmup:
        return step / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def micro_batches(items, max_pairs):
    batch, size = [], 0
    for item in items:
        n = len(item[0]["candidates"])
        if batch and size + n > max_pairs:
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += n
    if batch:
        yield batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(METHODS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--model", default="nvidia/llama-nemotron-rerank-1b-v2")
    ap.add_argument("--train", default=str(ROOT / "data/train-val-set/train.jsonl"))
    ap.add_argument("--teacher-scores", default=str(ROOT / "runs/teacher/train.jsonl"))
    ap.add_argument("--questions", type=int, default=30000, help="0 means all")
    ap.add_argument("--batch", type=int, default=64, help="questions per update")
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--precision", choices=["full", "bf16"], default="full",
                    help="precision of the stored weights; bf16 matches the release")
    ap.add_argument("--micro-pairs", type=int, default=21)
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "done.json").exists():
        print(f"{out} is already finished")
        return
    out.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(args.train)
    with open(args.teacher_scores) as f:
        teacher = [json.loads(line) for line in f]
    if [len(r["candidates"]) for r in rows] != [len(t) for t in teacher]:
        raise SystemExit("teacher scores do not line up with the training data")

    torch.manual_seed(args.seed)
    order = pick_subset(rows, args.questions)
    random.Random(args.seed).shuffle(order)
    gen = torch.Generator().manual_seed(args.seed + 777)
    student = StudentScorer(args.model, device=args.device)
    student.model.train()
    if args.checkpointing:
        student.model.gradient_checkpointing_enable()
    params = [p for p in student.model.parameters() if p.requires_grad]
    opt = (HostAdamW(params, lr=args.lr) if args.precision == "full"
           else torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01))
    before = [p.detach().to("cpu", copy=True) for p in params]

    total = math.ceil(len(order) / args.batch)
    warmup = max(1, int(total * 0.03))
    method, start = METHODS[args.method], time.time()
    log = open(out / "log.jsonl", "w")
    for step in range(total):
        # The release leaves its first update at a learning rate of 0; so do we.
        for group in opt.param_groups:
            group["lr"] = args.lr * lr_factor(step, total, warmup)
        ids = order[step * args.batch : (step + 1) * args.batch]
        sums = defaultdict(float)
        for part in micro_batches([(rows[i], teacher[i]) for i in ids], args.micro_pairs):
            docs = [str(c.get("text") or "") for r, _ in part for c in r["candidates"]]
            queries = [full_query(r) for r, _ in part for _ in r["candidates"]]
            scores = student.logits(student.collate(student.encode(queries, docs))).float()
            losses = []
            for s, (r, t) in zip(scores.split([len(t) for _, t in part]), part):
                y = torch.tensor([float(c.get("label") or 0) for c in r["candidates"]], device=s.device)
                loss, info = method(s, torch.tensor(t, device=s.device), y, gen)
                losses.append(loss)
                sums["loss"] += loss.item()
                for key, value in info.items():
                    sums[key] += value
            (torch.stack(losses).sum() / len(ids)).backward()
        if not math.isfinite(sums["loss"]):
            raise SystemExit(f"loss is not finite at step {step}")
        if args.precision == "full":
            opt.step(clip=1.0)
        else:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        opt.zero_grad()
        record = {"step": step + 1, "of": total, "minutes": round((time.time() - start) / 60, 2),
                  **{k: v / len(ids) for k, v in sums.items()}}
        log.write(json.dumps(record) + "\n")
        log.flush()
        if step % 10 == 0:
            print(record, flush=True)

    changed = sum((a != p.detach().cpu()).sum().item() for a, p in zip(before, params))
    student.model.save_pretrained(out / "model")
    student.tok.save_pretrained(out / "model")
    done = {**vars(args), "steps": total, "minutes": (time.time() - start) / 60,
            "share_of_bf16_weights_changed": changed / sum(p.numel() for p in params)}
    if torch.cuda.is_available():
        done["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (out / "done.json").write_text(json.dumps(done, indent=2))
    print(json.dumps(done, indent=2))


if __name__ == "__main__":
    main()
