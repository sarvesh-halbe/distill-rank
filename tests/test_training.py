import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from distillrank.losses import METHODS, rank_normalize, ranking_logprob, sample_rankings
from train import pick_subset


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


@pytest.mark.parametrize("precision", ["full", "bf16"])
def test_training_runs_end_to_end(tmp_path, precision):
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
    (tmp_path / "t.jsonl").write_text("[1.0, -1.0]\n" * 40)
    subprocess.run([sys.executable, ROOT / "scripts/train.py", "--method", "on_policy_grpo", "--seed", "0",
                    "--model", tmp_path / "m", "--train", tmp_path / "train.jsonl", "--precision", precision,
                    "--teacher-scores", tmp_path / "t.jsonl", "--questions", "0", "--batch", "8",
                    "--device", "cpu", "--out", tmp_path / "run"], check=True)
    done = json.loads((tmp_path / "run/done.json").read_text())
    assert done["steps"] == 5 and (tmp_path / "run/model/model.safetensors").exists()
