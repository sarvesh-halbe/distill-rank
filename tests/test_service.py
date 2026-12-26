import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distillrank.service import create_app


class SharedWords:
    """Counts words shared with the question, in place of a real model."""

    def score(self, questions, passages):
        if "crash" in questions[0]:
            raise RuntimeError("out of memory")
        return [float(len(set(q.lower().split()) & set(p.lower().split())))
                for q, p in zip(questions, passages)]


@pytest.fixture
def served(tmp_path):
    log = tmp_path / "logs" / "requests.jsonl"
    return TestClient(create_app(SharedWords(), "word-count", log), raise_server_exceptions=False), log


def test_ranks_best_first_and_logs_no_text(served):
    client, log = served
    body = {"question": "secret rice question", "passages": ["about cars", "secret rice", "rice"]}
    got = client.post("/rerank", json=body).json()
    assert [r["index"] for r in got["results"]] == [1, 2, 0]
    assert [r["rank"] for r in got["results"]] == [1, 2, 3]
    assert len(client.post("/rerank", json={**body, "top_k": 1}).json()["results"]) == 1
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["passages"] == 3 and lines[0]["total_ms"] >= lines[0]["model_ms"]
    assert "secret" not in log.read_text()
    stats = client.get("/stats").json()
    assert stats["requests"] == 2 and stats["p95_ms"] >= stats["p50_ms"]


def test_bad_input_and_failures(served):
    client, _ = served
    for body in ({"question": "q", "passages": []}, {"question": " ", "passages": ["a"]},
                 {"question": "q", "passages": ["a", " "]}, {"question": "q", "passages": ["a"] * 201}):
        assert client.post("/rerank", json=body).status_code == 422
    assert client.get("/stats").json() == {"requests": 0, "failed": 0}
    assert client.post("/rerank", json={"question": "crash", "passages": ["a"]}).status_code == 500
    assert client.get("/stats").json() == {"requests": 1, "failed": 1}


def test_page_and_health(served):
    client, _ = served
    assert "DistillRank demo" in client.get("/").text
    assert client.get("/health").json() == {"status": "ok", "model": "word-count"}


def test_send_requests_uses_real_rows_and_skips_blank_passages(served):
    from scripts.send_requests import send

    client, log = served
    rows = [{"query": "rice", "candidates": [{"text": "rice"}, {"text": " "}, {"text": "cars"}, {"text": "tea"}]}]
    assert len(send(client, rows, 3)) == 1
    assert json.loads(log.read_text())["passages"] == 2
