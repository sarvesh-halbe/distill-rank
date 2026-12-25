import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from measure_speed import measure


class Fake:
    def __init__(self):
        self.sizes = []

    def score(self, queries, docs):
        self.sizes.append(len(docs))
        return [0.0] * len(docs)


def test_warmup_is_not_counted_and_short_lists_are_skipped():
    rows = [{"query": "q", "candidates": [{"text": "a"}] * n} for n in (4, 4, 2)]
    fake = Fake()
    report = measure(fake, rows, [2, 4], warmup=1)
    assert report["2"]["questions"] == 3
    assert report["4"]["questions"] == 2
    assert fake.sizes == [2] * 4 + [4] * 3
