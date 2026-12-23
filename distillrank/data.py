"""Load the paper's validation, training and MAIR-11 question sets."""
import json
import os
import random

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
