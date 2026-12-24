"""A small web service that ranks passages for a question and logs its timing.

GET  /        the demo page
POST /rerank  {"question": "...", "passages": ["...", ...], "top_k": 5}
GET  /stats   how long recent requests took
GET  /health  which model is loaded

The log holds times and sizes only, never the question or the passages.
"""
import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

PAGE = Path(__file__).parent / "static" / "demo.html"
MAX_PASSAGES = 200


class Request(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    passages: list[str] = Field(min_length=1, max_length=MAX_PASSAGES)
    top_k: int | None = Field(default=None, ge=1)


class TimingLog:
    """One JSON line per request, plus the last 1,000 in memory for /stats."""

    def __init__(self, path=None, keep=1000):
        self.path, self.recent, self.lock = Path(path) if path else None, deque(maxlen=keep), threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, entry):
        with self.lock:
            self.recent.append(entry)
            if self.path:
                with open(self.path, "a") as f:
                    f.write(json.dumps(entry) + "\n")

    def stats(self):
        with self.lock:
            rows = list(self.recent)
        ok = [r for r in rows if r["ok"]]
        report = {"requests": len(rows), "failed": len(rows) - len(ok)}
        if ok:
            total = [r["total_ms"] for r in ok]
            pairs, seconds = sum(r["passages"] for r in ok), sum(r["model_ms"] for r in ok) / 1000
            report.update(p50_ms=round(float(np.percentile(total, 50)), 1),
                          p95_ms=round(float(np.percentile(total, 95)), 1),
                          passages_per_second=round(pairs / seconds, 1) if seconds else None)
        return report


def create_app(scorer, model_name, log_path=None):
    """scorer needs score(questions, passages) -> one number per pair."""
    app = FastAPI(title="DistillRank")
    log, one_at_a_time = TimingLog(log_path), threading.Lock()

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(PAGE)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name}

    @app.get("/stats")
    def stats():
        return log.stats()

    @app.post("/rerank")
    def rerank(req: Request):
        question = req.question.strip()
        if not question or any(not p.strip() for p in req.passages):
            raise HTTPException(422, "the question and every passage need some text")
        start = time.perf_counter()
        entry = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": model_name,
                 "passages": len(req.passages), "characters": sum(map(len, req.passages)), "ok": False}
        model_start = start
        try:
            with one_at_a_time:
                model_start = time.perf_counter()
                scores = scorer.score([question] * len(req.passages), req.passages)
            entry["ok"] = True
        finally:
            end = time.perf_counter()
            entry.update(wait_ms=round((model_start - start) * 1000, 2),
                         model_ms=round((end - model_start) * 1000, 2),
                         total_ms=round((end - start) * 1000, 2))
            log.add(entry)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[: req.top_k]
        return {"model": model_name, "total_ms": entry["total_ms"], "model_ms": entry["model_ms"],
                "results": [{"rank": r, "index": i, "score": scores[i], "text": req.passages[i]}
                            for r, i in enumerate(order, 1)]}

    return app
