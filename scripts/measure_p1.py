"""P1 measured results: extraction fidelity, quality checks and search recall.

Needs ATLAS_DSN. Writes results/p1.json.
"""

import csv
import difflib
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path

import psycopg

from atlas.data import store
from atlas.data.embed import Lsa
from atlas.data.extract import extract
from atlas.data.pipeline import build, write
from atlas.data.quality import check_examples
from atlas.maths.probability import wilson_interval
from render_books import render_all

ROOT = Path(__file__).resolve().parents[1]


def source_paragraphs(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text().splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def fidelity(pdfs: list[Path]) -> dict[str, object]:
    """Compare extracted paragraphs with the text the PDFs were typeset from."""
    total = exact = 0
    want_words: list[str] = []
    got_words: list[str] = []
    for pdf in pdfs:
        want = source_paragraphs(ROOT / "content" / f"{pdf.stem}.md")
        got = [p.text for s in extract(pdf) for p in s.paragraphs]
        total += len(want)
        exact += len(set(want) & set(got))
        want_words += " ".join(want).split()
        got_words += " ".join(got).split()
    matcher = difflib.SequenceMatcher(a=want_words, b=got_words, autojunk=False)
    wrong = [
        {"expected": " ".join(want_words[i:j]), "got": " ".join(got_words[k:m])}
        for tag, i, j, k, m in matcher.get_opcodes()
        if tag != "equal"
    ]
    matched = sum(b.size for b in matcher.get_matching_blocks())
    return {
        "paragraphs": total,
        "paragraphs_exact": exact,
        "words": len(want_words),
        "word_accuracy": matched / len(want_words),
        "differences": wrong,
    }


def main() -> None:
    dsn = os.environ["ATLAS_DSN"]
    with tempfile.TemporaryDirectory() as tmp:
        pdfs = render_all(Path(tmp))
        built = build(Path(tmp))
        extraction = fidelity(pdfs)
    write(built, ROOT / "data" / "versions")
    model = Lsa.fit([f"{c.section_title} {c.text}" for c in built.chunks])
    with (ROOT / "eval" / "retrieval_questions.tsv").open() as handle:
        questions = list(csv.DictReader(handle, delimiter="\t"))

    retrieval: dict[str, object] = {}
    with psycopg.connect(dsn, autocommit=True) as conn:
        store.load(conn, built.version, built.chunks, model)
        searches: dict[str, Callable[[str], list[store.Hit]]] = {
            "keyword": lambda q: store.keyword_search(conn, built.version, q),
            "lsa_vector": lambda q: store.vector_search(conn, built.version, model, q),
        }
        for name, search in searches.items():
            ranks = []
            for row in questions:
                found = [h.section for h in search(row["question"])]
                ranks.append(found.index(row["section"]) if row["section"] in found else None)
            result: dict[str, object] = {}
            for k in (1, 3):
                hits = sum(r is not None and r < k for r in ranks)
                low, high = wilson_interval(hits, len(ranks))
                result[f"recall@{k}"] = round(hits / len(ranks), 3)
                result[f"recall@{k}_95ci"] = [round(low, 3), round(high, 3)]
            result["missed_at_3"] = [
                q["question"] for q, r in zip(questions, ranks, strict=True) if r is None
            ]
            retrieval[name] = result

    words = sorted(c.words for c in built.chunks)
    report = {
        "config": {"max_words": 120, "lsa_dimensions": model.dimensions, "seed": "none used"},
        "data_version": built.version,
        "corpus": {
            "books": len(built.sources),
            "sections": len({c.section for c in built.chunks}),
            "chunks": len(built.chunks),
            "words_min_median_max": [words[0], words[len(words) // 2], words[-1]],
            "worked_example_lines_verified": sum(check_examples(c)[0] for c in built.chunks),
        },
        "extraction": extraction,
        "questions": len(questions),
        "retrieval": retrieval,
    }
    (ROOT / "results" / "p1.json").write_text(json.dumps(report, indent=2) + "\n")
    print(re.sub(r"\n\s+(?=[\d\]])", " ", json.dumps(report, indent=2)))


if __name__ == "__main__":
    main()
