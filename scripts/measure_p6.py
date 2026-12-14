"""P6: retrieval methods on the test questions, and when to refuse.

The refusal threshold is picked on the dev questions and reported on separate test ones.
"""

import csv
import tempfile
from pathlib import Path

from atlas.data.pipeline import build
from atlas.maths.probability import wilson_interval
from atlas.tutor.answer import THRESHOLD, answer
from atlas.tutor.retrieve import Index
from record import ROOT, record
from render_books import render_all


def questions(name: str) -> list[dict[str, str]]:
    with (ROOT / "eval" / name).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def decisions(index: Index, rows: list[dict[str, str]], threshold: float) -> tuple[float, float]:
    """Share of book questions answered, and share of other questions refused."""
    answered = [
        answer(index, r["question"], threshold).found for r in rows if r["section"] != "none"
    ]
    refused = [
        not answer(index, r["question"], threshold).found for r in rows if r["section"] == "none"
    ]
    return (
        sum(answered) / len(answered) if answered else float("nan"),
        sum(refused) / len(refused) if refused else float("nan"),
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        render_all(Path(tmp))
        built = build(Path(tmp))
    index = Index(built.chunks)
    test = questions("retrieval_questions.tsv")
    retrieval = {}
    for method in ("bm25", "lsa", "hybrid", "rerank"):
        found = [
            [index.chunks[i].section for i in index.search(r["question"], 3, method)] for r in test
        ]
        result: dict[str, object] = {}
        for k in (1, 3):
            hits = sum(r["section"] in f[:k] for r, f in zip(test, found, strict=True))
            result[f"recall@{k}"] = round(hits / len(test), 3)
            result[f"recall@{k}_95ci"] = [round(x, 3) for x in wilson_interval(hits, len(test))]
        retrieval[method] = result
    dev = questions("dev_questions.tsv")
    sweep = {t / 100: decisions(index, dev, t / 100) for t in range(10, 75, 5)}
    best = max(sweep, key=lambda t: (sum(sweep[t]), -t))
    answered, _ = decisions(index, test, THRESHOLD)
    _, refused = decisions(index, questions("test_out_of_scope.tsv"), THRESHOLD)
    metrics = {
        "retrieval": retrieval,
        "best_threshold_on_dev": best,
        "threshold_in_code": THRESHOLD,
        "dev_answered_and_refused": sweep[best],
        "test_book_questions_answered": answered,
        "test_other_questions_refused": refused,
    }
    record("p6", {"data_version": built.version}, metrics)
    print(metrics)


if __name__ == "__main__":
    main()
