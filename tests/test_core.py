import itertools
import math
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distillrank.metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, ndcg_ties_averaged, paired_ci, rank_order
from distillrank.optim import HostAdamW
from distillrank.scorers import QwenScorer, TeacherScorer, length_batches


def test_ndcg_by_hand():
    # One relevant passage in 2nd place: 1 / log2(3) = 0.63
    assert ndcg_at_k([1, 0, 2], [1, 0, 0]) == pytest.approx(0.6309, abs=1e-4)
    assert ndcg_at_k([0, 1, 2], [1, 0, 0]) == 1.0
    assert ndcg_at_k([0, 1], [0, 0]) == 0.0
    assert mrr_at_k([1, 0, 2], [1, 0, 0]) == 0.5


def test_tie_rules():
    assert rank_order([1.0, 1.0, 2.0], "first") == [2, 0, 1]
    assert rank_order([1.0, 1.0, 2.0], "last") == [2, 1, 0]


def test_ties_averaged_matches_every_order():
    rng = random.Random(0)
    for gain in ("exp", "linear"):
        for _ in range(100):
            n = rng.randint(1, 6)
            scores = [float(rng.randint(0, 2)) for _ in range(n)]
            labels = [float(rng.randint(0, 2)) for _ in range(n)]
            orders = [o for o in itertools.permutations(range(n))
                      if all(scores[a] >= scores[b] for a, b in zip(o, o[1:]))]
            by_hand = sum(ndcg_at_k(o, labels, 3, gain=gain) for o in orders) / len(orders)
            assert ndcg_ties_averaged(scores, labels, 3, gain=gain) == pytest.approx(by_hand)


def test_intervals():
    mean, low, high = bootstrap_ci([0.0, 1.0] * 500)
    assert mean == 0.5 and 0.46 < low < 0.48 and 0.52 < high < 0.54
    mean, low, high = paired_ci([0.6] * 50, [0.5] * 50)
    assert low == pytest.approx(0.1) and high == pytest.approx(0.1)


def test_batches_cover_everything_within_budget():
    lengths = [random.Random(i).randint(5, 512) for i in range(300)]
    batches = list(length_batches(lengths, 4096))
    assert sorted(i for b in batches for i in b) == list(range(300))
    assert all(max(lengths[i] for i in b) * len(b) <= 4096 for b in batches)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_host_adamw_matches_plain_adamw(dtype):
    torch.manual_seed(0)
    start = (torch.randn(64) * 0.02).to(dtype)
    plain = torch.nn.Parameter(start.clone())
    ours = torch.nn.Parameter(start.clone())
    a, b = torch.optim.AdamW([plain], lr=2e-6, weight_decay=0.01), HostAdamW([ours], lr=2e-6, dtype=dtype)
    for _ in range(20):
        g = torch.randn(64).to(dtype)
        plain.grad, ours.grad = g.clone(), g.clone()
        a.step(), b.step()
    assert torch.equal(plain, ours)


def test_host_adamw_keeps_small_updates():
    start = torch.full((8,), 0.02, dtype=torch.bfloat16)
    direct, hosted = torch.nn.Parameter(start.clone()), torch.nn.Parameter(start.clone())
    a, b = torch.optim.AdamW([direct], lr=2e-6), HostAdamW([hosted], lr=2e-6)
    for _ in range(200):
        direct.grad, hosted.grad = torch.ones_like(direct), torch.ones_like(hosted)
        a.step(), b.step()
    assert torch.equal(direct, start)
    assert (hosted < start).all()


class CharTokenizer:
    """One token per character, with a visible end-of-prompt marker."""
    pad_token, pad_token_id = "\0", 0

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) for c in text]}

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "|".join(m["content"] for m in messages) + "#"


def make_teacher(truncation):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, head_dim=8,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    teacher = TeacherScorer.__new__(TeacherScorer)
    teacher.tok = CharTokenizer()
    teacher.setup(Qwen3ForCausalLM(config), "cpu", 40, truncation)
    return teacher


def test_teacher_matches_full_logits():
    teacher = make_teacher("paper")
    queries, docs = ["cook rice"] * 3, ["boil water", "a", "the moon is far away"]
    for doc, got in zip(docs, teacher.score(queries, docs)):
        ids = torch.tensor([teacher.encode_one("cook rice", doc)])
        want = teacher.model(input_ids=ids).logits[0, -1, ord("Y")].item() / 5
        assert got == pytest.approx(want, abs=1e-4)


def test_truncation_modes():
    doc = "x" * 100
    paper = make_teacher("paper").encode_one("cook rice", doc)
    fixed = make_teacher("doc").encode_one("cook rice", doc)
    assert len(paper) == len(fixed) == 40
    assert paper[-1] != ord("#") and fixed[-1] == ord("#")


def test_qwen_matches_full_logits():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    class Tok(CharTokenizer):
        def __call__(self, texts, add_special_tokens=True):
            return {"input_ids": [[ord(c) for c in t] for t in texts]}

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, head_dim=8,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    scorer = QwenScorer.__new__(QwenScorer)
    scorer.tok = Tok()
    scorer.setup(Qwen3ForCausalLM(config), "cpu", 400)
    queries, docs = ["cook rice"] * 2, ["boil water", "x" * 500]
    encoded = scorer.encode(queries, docs)
    assert len(encoded[1]) == 400 and encoded[1][-len(scorer.tail):] == scorer.tail
    for ids, got in zip(encoded, scorer.score(queries, docs)):
        want = scorer.model(input_ids=torch.tensor([ids])).logits[0, -1]
        assert got == pytest.approx((want[ord("y")] - want[ord("n")]).item(), abs=1e-4)


def test_compare_pairs_questions_and_averages_seeds():
    from scripts.compare_models import compare

    rows = [{"dataset": "x", "candidates": [{"label": 1}, {"label": 0}]}] * 4
    good, bad = [[2.0, 1.0]] * 4, [[1.0, 2.0]] * 4
    got = compare(rows, [good, good], [good, bad], "validation")
    second = 1 / math.log2(3)
    assert got["a_minus_b"] == pytest.approx((1 - second) / 2)
    assert got["b_seeds"] == pytest.approx([1, second])
