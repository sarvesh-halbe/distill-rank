"""Store a student's weights in 8 bits.

Each row of a weight table is divided by one scale, so its numbers fit in the
whole numbers from -127 to 127. The model multiplies them back when it needs
them. The scoring layer, the norms and the biases keep their format.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

FILE = "int8.safetensors"


def to_int8(weight):
    scale = weight.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 127
    return torch.round(weight.float() / scale).to(torch.int8), scale


class Int8(nn.Module):
    def __init__(self, layer):
        super().__init__()
        values, scale = to_int8(layer.weight.data)
        self.register_buffer("values", values)
        self.register_buffer("scale", scale.to(layer.weight.dtype))

    @property
    def weight(self):
        return self.values.to(self.scale.dtype) * self.scale


class Int8Linear(Int8):
    def __init__(self, layer):
        super().__init__(layer)
        self.bias = layer.bias

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)


class Int8Embedding(Int8):
    """Looks rows up before scaling them, so the full table is never rebuilt."""

    def __init__(self, layer):
        super().__init__(layer)
        self.padding_idx = layer.padding_idx

    def forward(self, ids):
        return self.values[ids].to(self.scale.dtype) * self.scale[ids]


def compress(model, keep=("score", "classifier")):
    """Swap every linear layer and the word table, except the scoring layer."""
    model.set_input_embeddings(Int8Embedding(model.get_input_embeddings()))
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            full = f"{parent_name}.{name}".strip(".")
            if type(child) is nn.Linear and full.split(".")[0] not in keep:
                setattr(parent, name, Int8Linear(child))
    return model


def save(model, tok, folder):
    from safetensors.torch import save_file

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(folder)
    tok.save_pretrained(folder)
    save_file({k: v.contiguous().cpu().clone() for k, v in model.state_dict().items()}, folder / FILE)


def load(folder, dtype):
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForSequenceClassification

    config = AutoConfig.from_pretrained(folder, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_config(config, trust_remote_code=True, dtype=dtype)
    compress(model).load_state_dict(load_file(Path(folder) / FILE))
    return model


def size_mb(folder):
    return sum(p.stat().st_size for p in Path(folder).glob("*.safetensors")) / 1e6


def report(before, after):
    return json.dumps({"before_mb": round(size_mb(before), 1), "after_mb": round(size_mb(after), 1)})
