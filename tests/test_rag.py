import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distillrank.rag import build_prompt, contains, exact_match, f1, right_first, top_passages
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
