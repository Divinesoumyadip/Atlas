import json
from dataclasses import replace
from pathlib import Path

import pytest

from atlas.data import pipeline
from atlas.data.chunk import Chunk, chunk_sections, data_version
from atlas.data.extract import Paragraph, Section
from atlas.data.quality import check, check_examples, parse_linear


def section(*sizes: int) -> Section:
    paragraphs = [Paragraph(f"p{i} " + "word " * (n - 1), 1, 1) for i, n in enumerate(sizes)]
    return Section(1, "Chapter", "1.1", "Title", paragraphs)


def chunk(text: str) -> Chunk:
    return Chunk("id", "b", 1, "C", "1.1", "T", 1, 1, text)


def test_chunks_keep_paragraphs_whole() -> None:
    chunks = chunk_sections("b", [section(80, 80, 80)])
    assert [c.words for c in chunks] == [80, 80, 80]


def test_short_tail_joins_the_passage_before() -> None:
    assert [c.words for c in chunk_sections("b", [section(110, 13)])] == [123]
    with pytest.raises(ValueError):
        chunk_sections("b", [], max_words=0)


def test_version_changes_only_with_content() -> None:
    a = chunk("one")
    assert data_version([a]) == data_version([replace(a)])
    assert data_version([a]) != data_version([replace(a, text="two")])


def test_wrong_worked_example_is_caught() -> None:
    text = "Equation: 5x - 7 = 2x + 8. Step: 3x = 8 - 7. Answer: x = 5."
    verified, issues = check_examples(chunk(text))
    assert verified == 1
    assert [i.check for i in issues] == ["wrong_maths"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Equation: 2(x + 1) = 4.", "unreadable_example"),
        ("Step: x = 4.", "step_without_equation"),
    ],
)
def test_examples_that_cannot_be_checked_are_reported(text: str, expected: str) -> None:
    assert [i.check for i in check_examples(chunk(text))[1]] == [expected]


@pytest.mark.parametrize("text", ["x + 1", "x = y", "= 4", "2 x 3 = x", "4 = 4", "x * 2 = 4"])
def test_parser_refuses_what_it_does_not_understand(text: str) -> None:
    with pytest.raises(ValueError):
        parse_linear(text)


def test_quality_checks() -> None:
    bad = replace(chunk("sub- tract"), section_title="", page_end=0)
    assert {i.check for i in check([bad, bad])} == {
        "length",
        "duplicate",
        "extraction_residue",
        "metadata",
    }


def test_build_is_reproducible_and_written(pdf_dir: Path, tmp_path: Path) -> None:
    first, second = pipeline.build(pdf_dir), pipeline.build(pdf_dir)
    assert first == second
    folder = pipeline.write(first, tmp_path)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["chunks"] == len((folder / "chunks.jsonl").read_text().splitlines())
    assert len(manifest["sources"]) == 5


def test_build_fails_closed(pdf_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        pipeline.build(tmp_path)
    monkeypatch.setattr(pipeline, "check", lambda chunks: check([chunk("too short")]))
    with pytest.raises(pipeline.QualityError, match="length"):
        pipeline.build(pdf_dir)
