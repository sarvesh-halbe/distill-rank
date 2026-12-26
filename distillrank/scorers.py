"""Score (question, passage) pairs with a student or a teacher reranker."""
from pathlib import Path

import torch

from distillrank.compress import FILE, load


def length_batches(lengths, max_tokens):
    """Group pairs of similar length so little of each batch is padding."""
    batch = []
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        longest = lengths[batch[0]] if batch else lengths[i]
        if batch and longest * (len(batch) + 1) > max_tokens:
            yield batch
            batch = []
        batch.append(i)
    if batch:
        yield batch


class Scorer:
    max_len = 512

    def encode(self, queries, docs):
        raise NotImplementedError

    def logits(self, inputs):
        raise NotImplementedError

    def collate(self, encoded):
        width = max(len(ids) for ids in encoded)
        ids = torch.full((len(encoded), width), self.tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for row, seq in enumerate(encoded):
            ids[row, : len(seq)] = torch.tensor(seq)
            mask[row, : len(seq)] = 1
        return {"input_ids": ids.to(self.device), "attention_mask": mask.to(self.device)}

    @torch.inference_mode()
    def score(self, queries, docs, max_tokens=16384):
        encoded = self.encode(queries, docs)
        out = [0.0] * len(encoded)
        for batch in length_batches([len(e) for e in encoded], max_tokens):
            values = self.logits(self.collate([encoded[i] for i in batch])).float().tolist()
            for i, value in zip(batch, values):
                out[i] = value
        return out


class StudentScorer(Scorer):
    """Cross-encoder with one relevance output (Nemotron 1B, MXBAI).

    A folder from compress_model.py loads in 8 bits.
    """

    def __init__(self, name, device="cuda", dtype=torch.bfloat16, max_len=512):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device, self.max_len = device, max_len
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if (Path(name) / FILE).exists():
            model = load(name, dtype)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                name, trust_remote_code=True, dtype=dtype)
        self.model = model.to(device).eval()

    def encode(self, queries, docs):
        return self.tok(queries, docs, truncation=True, max_length=self.max_len)["input_ids"]

    def logits(self, inputs):
        return self.model(**inputs).logits[:, -1]


class TeacherScorer(Scorer):
    """ZeRank-2: relevance is the logit of "Yes" at the last position, over 5.

    truncation="paper" cuts the finished prompt at max_len, as the released
    code does. On long passages this removes the end-of-prompt marker, so the
    model is read in the middle of the passage. truncation="doc" shortens the
    passage instead and keeps the marker.
    """

    def __init__(self, name, device="cuda", dtype=torch.bfloat16, max_len=512,
                 truncation="paper"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.setup(AutoModelForCausalLM.from_pretrained(name, dtype=dtype),
                   device, max_len, truncation)

    def setup(self, model, device, max_len, truncation):
        if truncation not in ("paper", "doc"):
            raise ValueError(f"unknown truncation: {truncation}")
        self.device, self.max_len, self.truncation = device, max_len, truncation
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = model.to(device).eval()
        self.yes = self.tok.encode("Yes", add_special_tokens=False)[0]

    def prompt(self, query, doc):
        messages = [{"role": "system", "content": query.strip()},
                    {"role": "user", "content": doc.strip()}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def ids(self, text):
        return self.tok(text)["input_ids"]

    def encode_one(self, query, doc):
        ids = self.ids(self.prompt(query, doc))
        if len(ids) <= self.max_len:
            return ids
        if self.truncation == "doc":
            doc_ids = self.tok(doc.strip(), add_special_tokens=False)["input_ids"]
            keep = len(doc_ids) - (len(ids) - self.max_len)
            while keep > 0:
                ids = self.ids(self.prompt(query, self.tok.decode(doc_ids[:keep])))
                if len(ids) <= self.max_len:
                    return ids
                keep -= max(1, len(ids) - self.max_len)
        return ids[: self.max_len]

    def encode(self, queries, docs):
        return [self.encode_one(q, d) for q, d in zip(queries, docs)]

    def logits(self, inputs):
        # Only the last position goes through the output layer. The full table
        # (batch x length x vocabulary) would not fit in 12 GB.
        hidden = self.model.model(**inputs, use_cache=False).last_hidden_state
        last = inputs["attention_mask"].sum(1) - 1
        rows = torch.arange(hidden.size(0), device=hidden.device)
        return self.model.lm_head(hidden[rows, last])[:, self.yes].float() / 5.0


class QwenScorer(Scorer):
    """Qwen3-Reranker, with the prompt from its model card.

    The score is logit("yes") - logit("no"). It ranks passages in the same
    order as the model card's probability of "yes", with fewer rounded ties.
    """
    prefix = ("<|im_start|>system\nJudge whether the Document meets the requirements based on "
              "the Query and the Instruct provided. Note that the answer can only be \"yes\" or "
              "\"no\".<|im_end|>\n<|im_start|>user\n")
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    task = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(self, name, device="cuda", dtype=torch.bfloat16, max_len=512):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.setup(AutoModelForCausalLM.from_pretrained(name, dtype=dtype), device, max_len)

    def setup(self, model, device, max_len):
        self.device, self.max_len = device, max_len
        self.model = model.to(device).eval()
        self.head = self.tok.encode(self.prefix, add_special_tokens=False)
        self.tail = self.tok.encode(self.suffix, add_special_tokens=False)
        self.answers = [self.tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "no")]

    def encode(self, queries, docs):
        room = self.max_len - len(self.head) - len(self.tail)
        texts = [f"<Instruct>: {self.task}\n<Query>: {q}\n<Document>: {d}"
                 for q, d in zip(queries, docs)]
        return [self.head + ids[:room] + self.tail
                for ids in self.tok(texts, add_special_tokens=False)["input_ids"]]

    def logits(self, inputs):
        hidden = self.model.model(**inputs, use_cache=False).last_hidden_state
        last = inputs["attention_mask"].sum(1) - 1
        rows = torch.arange(hidden.size(0), device=hidden.device)
        both = self.model.lm_head(hidden[rows, last])[:, self.answers].float()
        return both[:, 0] - both[:, 1]
