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
from distillrank.data import full_query, load_jsonl, pick_subset
from distillrank.losses import METHODS
from distillrank.optim import HostAdamW
from distillrank.scorers import StudentScorer


def lr_factor(step, total, warmup):
    if step < warmup:
        return step / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def micro_batches(lengths, max_pairs, max_tokens):
    """Group one update's questions so that little of each batch is padding.

    lengths: for each question, the token count of each of its pairs. Every
    question stays whole. Gradients add up over the update, so the grouping
    changes the speed and not the result, apart from rounding.
    """
    batch, size = [], 0
    for q in sorted(range(len(lengths)), key=lambda q: -max(lengths[q])):
        n = len(lengths[q])
        longest = max(lengths[batch[0]]) if batch else 0
        if batch and (size + n > max_pairs or longest * (size + n) > max_tokens):
            yield batch
            batch, size = [], 0
        batch.append(q)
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
    ap.add_argument("--micro-pairs", type=int, default=21, help="most pairs in one GPU batch")
    ap.add_argument("--micro-tokens", type=int, default=10752,
                    help="most tokens in one GPU batch, unless one question needs more")
    ap.add_argument("--checkpoint-above", type=int, default=2048,
                    help="save memory by recomputing when a batch has more tokens than this")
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
        teacher = dict(json.loads(line) for line in f)
    torch.manual_seed(args.seed)
    order = pick_subset(rows, args.questions)
    if any(len(teacher.get(i, ())) != len(rows[i]["candidates"]) for i in order):
        raise SystemExit("teacher scores are missing or do not line up with the training data")
    random.Random(args.seed).shuffle(order)
    gen = torch.Generator()
    student = StudentScorer(args.model, device=args.device)
    student.model.train()
    params = [p for p in student.model.parameters() if p.requires_grad]
    opt = HostAdamW(params, lr=args.lr,
                    dtype=torch.float32 if args.precision == "full" else torch.bfloat16)
    before = [p.detach().to("cpu", copy=True) for p in params]

    total = math.ceil(len(order) / args.batch)
    warmup = max(1, int(total * 0.03))
    method, start, pairs = METHODS[args.method], time.time(), 0
    real_tokens = all_tokens = 0
    log = open(out / "log.jsonl", "w")
    for step in range(total):
        # The release leaves its first update at a learning rate of 0; so do we.
        for group in opt.param_groups:
            group["lr"] = args.lr * lr_factor(step, total, warmup)
        ids = order[step * args.batch : (step + 1) * args.batch]
        sums = defaultdict(float)
        encoded = [student.encode([full_query(rows[i])] * len(teacher[i]),
                                  [str(c.get("text") or "") for c in rows[i]["candidates"]]) for i in ids]
        lengths = [[len(e) for e in question] for question in encoded]
        for part in micro_batches(lengths, args.micro_pairs, args.micro_tokens):
            inputs = student.collate([e for q in part for e in encoded[q]])
            real_tokens += int(inputs["attention_mask"].sum())
            all_tokens += inputs["input_ids"].numel()
            if inputs["input_ids"].numel() > args.checkpoint_above:
                student.model.gradient_checkpointing_enable()
            else:
                student.model.gradient_checkpointing_disable()
            scores = student.logits(inputs).float()
            pairs += len(scores)
            losses = []
            for q, s in zip(part, scores.split([len(encoded[q]) for q in part])):
                row = ids[q]
                y = torch.tensor([float(c.get("label") or 0) for c in rows[row]["candidates"]],
                                 device=s.device)
                # Seeded per question, so the draws don't depend on the grouping.
                gen.manual_seed((args.seed + 777) * 1_000_003 + row)
                loss, info = method(s, torch.tensor(teacher[row], device=s.device), y, gen)
                losses.append(loss)
                sums["loss"] += loss.item()
                for key, value in info.items():
                    sums[key] += value
            (torch.stack(losses).sum() / len(ids)).backward()
        if not math.isfinite(sums["loss"]):
            raise SystemExit(f"loss is not finite at step {step}")
        opt.step(clip=1.0)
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
            "pairs_per_second": pairs / (time.time() - start),
            "share_of_tokens_padding": 1 - real_tokens / all_tokens,
            "share_of_bf16_weights_changed": changed / sum(p.numel() for p in params)}
    if torch.cuda.is_available():
        done["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
    (out / "done.json").write_text(json.dumps(done, indent=2))
    print(json.dumps(done, indent=2))


if __name__ == "__main__":
    main()
