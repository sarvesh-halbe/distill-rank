import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distillrank.compress import Int8Linear, compress, save, size_mb
from distillrank.scorers import StudentScorer


def small_model(kind):
    size = dict(vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_labels=1, pad_token_id=0,
                initializer_range=0.2)  # larger than usual, so passages get clearly different scores
    if kind == "llama":
        from transformers import LlamaConfig, LlamaForSequenceClassification
        return LlamaForSequenceClassification(LlamaConfig(**size, num_key_value_heads=2))
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification
    return DebertaV2ForSequenceClassification(DebertaV2Config(
        **size, relative_attention=True, max_relative_positions=16, position_biased_input=False, type_vocab_size=0,
        pos_att_type=["p2c", "c2p"], norm_rel_ebd="layer_norm", share_att_key=True))


@pytest.mark.parametrize("kind", ["llama", "deberta"])
def test_saved_copy_is_smaller_and_scores_almost_the_same(kind, tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    torch.manual_seed(0)
    words = ["[PAD]", "[UNK]"] + [f"w{i}" for i in range(62)]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]")
    model = small_model(kind).eval()
    model.save_pretrained(tmp_path / "full")
    tok.save_pretrained(tmp_path / "full")

    full = StudentScorer(str(tmp_path / "full"), device="cpu", dtype=torch.float32)
    questions, passages = ["w1 w2"] * 8, [f"w{i} w{i + 9} w{i + 20}" for i in range(8)]
    expected = full.score(questions, passages)
    save(compress(full.model), full.tok, tmp_path / "small")
    small = StudentScorer(str(tmp_path / "small"), device="cpu", dtype=torch.float32)
    got = small.score(questions, passages)

    assert got == pytest.approx(full.score(questions, passages), abs=1e-6)
    spread = max(expected) - min(expected)
    assert max(abs(a - b) for a, b in zip(got, expected)) < 0.1 * spread
    assert sum(isinstance(m, Int8Linear) for m in small.model.modules()) > 8
    assert size_mb(tmp_path / "small") < 0.45 * size_mb(tmp_path / "full")
