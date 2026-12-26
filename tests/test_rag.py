import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distillrank.rag import build_prompt, contains, exact_match, f1, right_first, top_passages
from scripts import rag_answer
from scripts.rag_answer import answer_all, grade, make_conditions

ROWS = [{"id": "q1", "query": "Capital of France?", "answers": ["Paris"], "candidates": [
            {"id": "a", "text": "Lyon is a city.", "label": 0},
            {"id": "b", "text": "Paris is the capital of France.", "label": 1}]},
        {"id": "q2", "query": "Who wrote Emma?", "answers": ["Jane Austen"], "candidates": [
            {"id": "c", "text": "Jane Austen wrote Emma.", "label": 1},
            {"id": "d", "text": "Emma is a name.", "label": 0}]}]


class FirstPassage:
    """Replies with the first passage, so better ranking gives better answers."""
    calls = 0

    def answer(self, prompts):
        self.calls += len(prompts)
        return [p.split("\n\n")[0] for p in prompts]


def test_grades():
    assert exact_match("The Paris.", ["paris"]) == 1.0
    assert exact_match("Paris, France", ["Paris"]) == 0.0
    assert f1("Paris France", ["Paris"]) == pytest.approx(2 / 3)
    assert contains("It is Paris, France", ["Paris"]) == 1.0
    assert contains("a comparison", ["Paris"]) == 0.0
    assert contains("anything", ["the"]) == 0.0


def test_picks():
    assert top_passages(ROWS[0], None, 1) == [0]
    assert top_passages(ROWS[0], [0.1, 0.9], 1) == [1]
    assert right_first(ROWS[0], 2) == [1, 0]
    assert build_prompt("Q?", ["one two three"], max_words=2) == "[1] one two\n\nQuestion: Q?"


def test_same_passages_are_answered_once(tmp_path):
    saved = {"good": [[0.0, 1.0], [1.0, 0.0]], "bad": [[1.0, 0.0], [0.0, 1.0]]}
    picks = make_conditions(ROWS, saved, 1)
    llm, cache = FirstPassage(), tmp_path / "cache.jsonl"
    answers, new = answer_all(ROWS, picks, llm, cache, 4, "m")
    assert new == llm.calls == 6  # 2 with no passages, 2 for each question's 2 passages
    again, new = answer_all(ROWS, picks, llm, cache, 4, "m")
    assert again == answers and new == 0 and llm.calls == 6
    report = grade(ROWS, answers)
    assert report["good"]["contains"]["mean"] == 1.0
    assert report["good"] == report["right_first"]
    assert report["bad"]["contains"]["mean"] == 0.0
    assert report["good"]["contains"]["minus_bm25"] == 0.5


def test_whole_run_with_a_saved_reranker(tmp_path, monkeypatch):
    (tmp_path / "top100").mkdir()
    (tmp_path / "top100/nq.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    (tmp_path / "best.nq.jsonl").write_text("[0.1, 0.9]\n[0.8, 0.2]\n")
    monkeypatch.setattr(rag_answer, "Answerer", lambda name: FirstPassage())
    monkeypatch.setattr(sys, "argv", [
        "rag_answer.py", "--llm", "fake", "--rerankers", "best", "--sets", "nq", "--k", "1",
        "--data", str(tmp_path), "--scores", str(tmp_path), "--out", str(tmp_path / "out")])
    rag_answer.main()
    report = json.loads((tmp_path / "out/report.nq.json").read_text())["conditions"]
    assert report["best"]["contains"]["mean"] == 1.0
    assert report["bm25"]["contains"]["mean"] == 0.5


def test_right_passage_moves_and_the_others_keep_their_order():
    from scripts.rag_position import place_conditions

    def row(labels):
        return {"candidates": [{"label": x} for x in labels]}

    rows = [row([0, 1, 0, 0]), row([1, 1, 0, 0]), row([0, 0, 0, 1])]
    kept, picks = place_conditions(rows, [[4, 3, 2, 1]] * 3, k=3)
    assert kept == rows[:1]
    assert [picks[f"place_{p}"][0] for p in (1, 2, 3)] == [[1, 0, 2], [0, 1, 2], [0, 2, 1]]
    assert picks["removed"] == [[0, 2]]


def test_average_rag_over_seeds():
    from scripts.average_rag import compare

    rows = [{"gold": ["Paris"], "s0": "Paris", "s1": "Lyon", "bm25": "Lyon"},
            {"gold": ["Jane Austen"], "s0": "Jane Austen", "s1": "Jane Austen", "bm25": "Emma"}]
    got = compare(rows, ["s0", "s1"], ["bm25"])["exact_match"]
    assert got["a_seeds"] == [1.0, 0.5]
    assert got["a"] == got["a_minus_b"] == 0.75
    with pytest.raises(SystemExit):
        compare(rows, ["s9"], ["bm25"])
