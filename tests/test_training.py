import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillrank.data import build_hard_mair, pick_subset, repeats_query
from distillrank.losses import METHODS, rank_normalize, ranking_logprob, sample_rankings


def test_rank_normalize_shares_ties():
    assert rank_normalize(torch.tensor([3.0, 1.0, 1.0, 9.0])).tolist() == pytest.approx([2 / 3, 1 / 6, 1 / 6, 1])


def test_samples_match_their_probability():
    s = torch.tensor([1.0, 0.0, -0.5])
    draws = sample_rankings(s, 60000, 2, torch.Generator().manual_seed(0))
    counts = Counter(map(tuple, draws.tolist()))
    pairs = torch.tensor(list(counts))
    for pair, logp in zip(counts, ranking_logprob(s, pairs)):
        assert counts[pair] / 60000 == pytest.approx(logp.exp().item(), abs=0.01)


@pytest.mark.parametrize("method", list(METHODS))
def test_each_method_learns_the_right_order(method):
    t, y = torch.tensor([2.0, 0.0, -1.0, -2.0]), torch.tensor([1.0, 0, 0, 0])
    s = torch.nn.Parameter(torch.tensor([-0.5, 0.0, 0.2, 0.3]))
    opt, gen = torch.optim.Adam([s], lr=0.05), torch.Generator().manual_seed(0)
    for _ in range(300):
        opt.zero_grad()
        METHODS[method](s, t, y, gen)[0].backward()
        opt.step()
    assert s.argmax() == 0
    if method != "sft":
        assert s.argsort(descending=True).tolist() == [0, 1, 2, 3]


def test_subset_keeps_the_mix():
    rows = [{"dataset": "a"}] * 750 + [{"dataset": "b"}] * 250
    picked = pick_subset(rows, 100)
    assert Counter(rows[i]["dataset"] for i in picked) == {"a": 75, "b": 25}
    assert picked == pick_subset(rows, 100)


@pytest.mark.parametrize("precision,limit", [("full", 0), ("full", 10**6), ("bf16", 0)])
def test_training_runs_end_to_end(tmp_path, precision, limit):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForSequenceClassification, PreTrainedTokenizerFast

    words = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "rice", "water", "moon", "boil", "far"])}
    tok = Tokenizer(models.WordLevel(words, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]").save_pretrained(tmp_path / "m")
    LlamaForSequenceClassification(LlamaConfig(
        vocab_size=7, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_labels=1, pad_token_id=0)).save_pretrained(tmp_path / "m")
    row = {"dataset": "a", "instruction": "", "query": "boil rice",
           "candidates": [{"text": "water boil", "label": 1}, {"text": "moon far", "label": 0}]}
    (tmp_path / "train.jsonl").write_text((json.dumps(row) + "\n") * 40)
    (tmp_path / "t.jsonl").write_text("".join(f"[{i}, [1.0, -1.0]]\n" for i in range(40)))
    subprocess.run([sys.executable, ROOT / "scripts/train.py", "--method", "on_policy_grpo", "--seed", "0",
                    "--model", tmp_path / "m", "--train", tmp_path / "train.jsonl", "--precision", precision,
                    "--teacher-scores", tmp_path / "t.jsonl", "--questions", "0", "--batch", "8", "--checkpoint-above", str(limit),
                    "--device", "cpu", "--out", tmp_path / "run"], check=True)
    done = json.loads((tmp_path / "run/done.json").read_text())
    assert done["steps"] == 5 and (tmp_path / "run/model/model.safetensors").exists()


def test_teacher_scoring_resumes_and_puts_the_sample_first(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import score_teacher

    class FakeTeacher:
        def __init__(self, *args, **kwargs):
            pass

        def score(self, queries, docs):
            return [float(d) for d in docs]

    rows = [{"dataset": "ab"[i % 2], "query": "q", "candidates": [
        {"text": str(i), "label": 1}, {"text": str(-i - 1), "label": 0}]} for i in range(50)]
    (tmp_path / "in.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(score_teacher, "TeacherScorer", FakeTeacher)
    base = ["x", "--input", str(tmp_path / "in.jsonl"), "--output", str(tmp_path / "out.jsonl"),
            "--first", "10", "--chunk", "4"]
    monkeypatch.setattr(sys, "argv", base + ["--first-only"])
    score_teacher.main()
    lines = (tmp_path / "out.jsonl").read_text().splitlines()
    assert [json.loads(x)[0] for x in lines] == pick_subset(rows, 10)
    (tmp_path / "out.jsonl").write_text("\n".join(lines[:7]) + "\n[3, [1.")
    monkeypatch.setattr(sys, "argv", base)
    score_teacher.main()
    got = dict(json.loads(x) for x in (tmp_path / "out.jsonl").read_text().splitlines())
    assert got == {i: [float(i), float(-i - 1)] for i in range(50)}


def test_hard_mair_uses_search_results(tmp_path):
    from datasets import Dataset

    docs = ["boil rice in water", "rice pudding with milk", "the moon is far", "water the plants"]
    Dataset.from_dict({"id": list("abcd"), "doc": docs}).save_to_disk(tmp_path / "docs/T/docs")
    Dataset.from_list([{"query": "cook rice", "instruction": "", "labels": [
        {"id": "a", "score": 2}, {"id": "c", "score": 1}]}]).save_to_disk(tmp_path / "queries/T/queries")
    row = build_hard_mair(tmp_path, depth=2, subsets=["T"])[0]
    assert {c["id"]: c["label"] for c in row["candidates"]} == {"a": 2.0, "b": 0.0}
    assert row["ideal_labels"] == [2.0, 1.0]


def test_copies_of_the_question_are_dropped():
    argument = " ".join(f"word{i}" for i in range(25))
    assert repeats_query(argument, "A title\n" + argument + ".")
    assert repeats_query("How to cook rice?", "how to cook rice")
    assert not repeats_query("cook rice", "how to cook rice")


def test_search_sets_match_the_bm25_script():
    from scripts.prepare_top100 import ndcg10
    from scripts.score_model import summarize_search

    qrels = {"a": 3, "b": 1, "missed": 2}
    row = {"dataset": "dl19", "qrels": qrels,
           "candidates": [{"id": d, "label": qrels.get(d, 0)} for d in "xbya"]}
    got = summarize_search([row], [[0.0, 2.0, 1.0, 3.0]], 10, "linear")
    assert got["bm25_ndcg@10"] == pytest.approx(ndcg10(list("xbya"), qrels))
    assert got["ndcg@10"] == pytest.approx(ndcg10(list("abyx"), qrels))


def test_micro_batches_keep_questions_whole_and_save_padding():
    from scripts.train import micro_batches

    gen = torch.Generator().manual_seed(0)
    lengths = [torch.randint(20, 500, (int(torch.randint(2, 12, (1,), generator=gen)),), generator=gen).tolist()
               for _ in range(64)]
    parts = list(micro_batches(lengths, 21, 10752))
    assert sorted(q for part in parts for q in part) == list(range(64))
    assert all(sum(len(lengths[q]) for q in part) <= 21 for part in parts)

    def tokens(parts):
        return sum(max(max(lengths[q]) for q in p) * sum(len(lengths[q]) for q in p) for p in parts)
    assert all(tokens([p]) <= 3000 or len(p) == 1 for p in micro_batches(lengths, 64, 3000))
    assert tokens(parts) < tokens([list(range(i, i + 2)) for i in range(0, 64, 2)])
