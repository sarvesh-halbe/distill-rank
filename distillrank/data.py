"""Load the paper's validation, training and MAIR-11 question sets."""
import json
import os
import random
import re
from collections import defaultdict

MAIR_SUBSETS = [
    "ArguAna", "Core_2017", "DD_2016", "FiQA", "LitSearch", "NFCorpus",
    "Quora", "SciDocs", "SciFact", "Trec-Covid", "Touche",
]


def full_query(row):
    instruction = (row.get("instruction") or "").strip()
    query = (row.get("query") or "").strip()
    return f"{instruction}\n\n{query}".strip()


def usable(row):
    texts = [(c.get("text") or "").strip() for c in row.get("candidates") or []]
    return sum(bool(t) for t in texts) >= 2


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if usable(r)]


def pick_subset(rows, n, seed=0):
    """Row numbers of a fixed sample that keeps the mix of sources."""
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


def load_mair(root, subsets=MAIR_SUBSETS):
    """Rebuild the MAIR-11 pools the way the released code does.

    Each pool is the question's labelled passages. Pools under six passages
    are filled with random ones, using the same seed as the release.
    """
    from datasets import load_from_disk

    rows = []
    for name in subsets:
        docs = load_from_disk(os.path.join(root, "docs", name, "docs"))
        queries = load_from_disk(os.path.join(root, "queries", name, "queries"))
        text = {str(i): str(d) for i, d in zip(docs["id"], docs["doc"])}
        doc_ids = [str(i) for i in docs["id"]]
        rng = random.Random(42)
        for q in queries:
            if not str(q.get("query") or "").strip():
                continue
            pool, seen = [], set()
            for item in q.get("labels") or []:
                did = str(item.get("id") or "")
                if did and did not in seen and text.get(did, "").strip():
                    seen.add(did)
                    pool.append({"text": text[did], "label": float(item.get("score") or 0)})
            if len(pool) < 6:
                rest = [d for d in doc_ids if d not in seen]
                rng.shuffle(rest)
                pool += [{"text": text[d], "label": 0.0}
                         for d in rest[: 6 - len(pool)] if text[d].strip()]
            if len(pool) >= 2:
                rows.append({"dataset": f"MAIR_{name}", "candidates": pool,
                             "query": str(q["query"]),
                             "instruction": str(q.get("instruction") or "")})
    return rows


def words(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def repeats_query(query, passage):
    """True if a passage is the question itself, as in ArguAna's collection."""
    q, p = words(query), words(passage)
    return p == q or (len(q.split()) >= 20 and q in p)


def build_hard_mair(root, depth=30, subsets=MAIR_SUBSETS):
    """MAIR-11 with realistic wrong passages: each question's BM25 top results.

    Labels come from the release, and unlabelled passages count as 0. The
    ideal ranking uses every labelled passage, also those BM25 missed.
    Unlabelled copies of the question are dropped, as BEIR does for ArguAna.
    """
    import bm25s
    from datasets import load_from_disk

    rows = []
    for name in subsets:
        docs = load_from_disk(os.path.join(root, "docs", name, "docs"))
        queries = [q for q in load_from_disk(os.path.join(root, "queries", name, "queries"))
                   if str(q.get("query") or "").strip()]
        kept = [(str(i), str(d)) for i, d in zip(docs["id"], docs["doc"]) if str(d or "").strip()]
        index = bm25s.BM25()
        index.index(bm25s.tokenize([d for _, d in kept], stopwords="en", show_progress=False),
                    show_progress=False)
        found, _ = index.retrieve(
            bm25s.tokenize([str(q["query"]) for q in queries], stopwords="en", show_progress=False),
            k=min(depth + 10, len(kept)), show_progress=False)
        known = {i for i, _ in kept}
        for q, hits in zip(queries, found):
            labels = {str(x["id"]): float(x.get("score") or 0)
                      for x in q.get("labels") or [] if str(x["id"]) in known}
            hits = [h for h in hits if kept[h][0] in labels
                    or not repeats_query(str(q["query"]), kept[h][1])][:depth]
            rows.append({"dataset": f"MAIR_{name}", "query": str(q["query"]),
                         "instruction": str(q.get("instruction") or ""),
                         "candidates": [{"id": kept[h][0], "text": kept[h][1],
                                         "label": labels.get(kept[h][0], 0.0)} for h in hits],
                         "ideal_labels": sorted(labels.values(), reverse=True)[:100]})
    return rows
