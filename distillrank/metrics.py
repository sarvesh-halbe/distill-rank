"""Ranking metrics and confidence intervals.

nDCG and MRR follow the paper's released evaluation code: gain is 2^label - 1
and the cutoff is k = 6.
"""
import math

import numpy as np


def rank_order(scores, ties="first"):
    """Candidate indices from best to worst.

    ties="first" keeps the original order when scores are equal, as the
    released code does. ties="last" reverses it. A gap between the two means
    the metric depends on how the candidates happened to be listed.
    """
    n = len(scores)
    if ties == "first":
        return sorted(range(n), key=lambda i: (-scores[i], i))
    if ties == "last":
        return sorted(range(n), key=lambda i: (-scores[i], -i))
    raise ValueError(f"unknown tie rule: {ties}")


def _dcg(labels, gain):
    return sum((2.0 ** r - 1.0 if gain == "exp" else max(r, 0.0)) / math.log2(2.0 + i)
               for i, r in enumerate(labels))


def ndcg_at_k(order, labels, k=6, ideal_labels=None, gain="exp"):
    """gain="exp" follows the paper. gain="linear" follows trec_eval."""
    ideal = _dcg(sorted(labels if ideal_labels is None else ideal_labels, reverse=True)[:k], gain)
    if ideal <= 1e-12:
        return 0.0
    return _dcg([labels[i] for i in order[:k]], gain) / ideal


def ndcg_ties_averaged(scores, labels, k=6, ideal_labels=None, gain="exp"):
    """nDCG averaged over every order of the tied passages.

    Each passage in a tie gets the average gain of its group, so the order in
    which the candidates were listed no longer matters.
    """
    ideal = _dcg(sorted(labels if ideal_labels is None else ideal_labels, reverse=True)[:k], gain)
    if ideal <= 1e-12:
        return 0.0
    groups = {}
    for score, label in zip(scores, labels):
        groups.setdefault(score, []).append(2.0 ** label - 1.0 if gain == "exp" else max(label, 0.0))
    gains = [sum(g) / len(g) for _, g in sorted(groups.items(), reverse=True) for _ in g]
    return sum(g / math.log2(2.0 + i) for i, g in enumerate(gains[:k])) / ideal


def mrr_at_k(order, labels, k=6):
    for rank, i in enumerate(order[:k], start=1):
        if labels[i] > 0:
            return 1.0 / rank
    return 0.0


def bootstrap_ci(values, n_resamples=10000, seed=42, chunk=500):
    """Mean and 95% interval from resampling the questions."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        means.append(values[rng.integers(0, len(values), (m, len(values)))].mean(1))
    low, high = np.percentile(np.concatenate(means), [2.5, 97.5])
    return float(values.mean()), float(low), float(high)


def paired_ci(a, b, **kwargs):
    """Mean of a - b on the same questions, with its 95% interval."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("a and b must cover the same questions")
    return bootstrap_ci(a - b, **kwargs)
