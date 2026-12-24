"""Pick passages for a question, build the prompt, and grade the answer."""
import re
import string
from collections import Counter

from distillrank.metrics import rank_order

SYSTEM = ("Answer the question with a short phrase, as few words as possible. "
          "Do not explain. If passages are given, use them.")


def top_passages(row, scores, k=5):
    """Indices of the k best passages. scores=None keeps BM25's order."""
    order = range(len(row["candidates"])) if scores is None else rank_order(scores)
    return list(order)[:k]


def right_first(row, k=5):
    """The best possible reranker: relevant passages first, then BM25's order."""
    c = row["candidates"]
    return sorted(range(len(c)), key=lambda i: (-float(c[i]["label"]), i))[:k]


def build_prompt(question, passages, max_words=150):
    blocks = [f"[{i}] {' '.join(p.split()[:max_words])}" for i, p in enumerate(passages, 1)]
    return "\n\n".join(blocks + [f"Question: {question.strip()}"])


def normalize(text):
    """SQuAD's rule: lower case, no punctuation, no articles, single spaces."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def exact_match(answer, golds):
    return float(any(normalize(answer) == normalize(g) for g in golds))


def f1(answer, golds):
    """Word overlap with the closest gold answer."""
    def one(a, b):
        a, b = normalize(a).split(), normalize(b).split()
        same = sum((Counter(a) & Counter(b)).values())
        return 2 * same / (len(a) + len(b)) if same else 0.0
    return max((one(answer, g) for g in golds), default=0.0)


def contains(answer, golds):
    """The gold answer appears in the reply, as whole words."""
    reply = f" {normalize(answer)} "
    return float(any(normalize(g) and f" {normalize(g)} " in reply for g in golds))
