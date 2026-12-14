from pathlib import Path

import pytest
from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

from atlas.data.extract import extract, join_lines, read_lines
from measure_p1 import fidelity


def test_text_survives_the_pdf_round_trip(pdf_dir: Path) -> None:
    result = fidelity(sorted(pdf_dir.glob("*.pdf")))
    assert result["differences"] == []
    assert result["paragraphs_exact"] == result["paragraphs"]


def test_sections_carry_chapter_and_pages(pdf_dir: Path) -> None:
    sections = extract(pdf_dir / "ch2-linear-equations.pdf")
    assert [s.number for s in sections] == ["2.1", "2.2", "2.3", "2.4", "2.5"]
    assert sections[0].chapter_title == "Linear equations"
    pages = [p.page_start for s in sections for p in s.paragraphs]
    assert pages == sorted(pages) and pages[-1] > 1


@pytest.mark.parametrize(
    ("lines", "seen", "expected"),
    [
        (["we sub-", "tract two"], set(), "we subtract two"),
        (["a one-", "step rule"], {"one-step"}, "a one-step rule"),
        (["5x -", "7 = 8"], set(), "5x - 7 = 8"),
        # Known limit: a compound seen only once, split at a line end, loses its hyphen.
        (["a two-", "sided test"], set(), "a twosided test"),
    ],
)
def test_join_lines(lines: list[str], seen: set[str], expected: str) -> None:
    assert join_lines(lines, seen) == expected


def make_pdf(path: Path, *lines: str) -> Path:
    canvas = Canvas(str(path))
    for i, line in enumerate(lines):
        canvas.drawString(50, 700 - 30 * i, line)
    canvas.showPage()
    canvas.save()
    return path


@pytest.mark.parametrize(
    ("lines", "message"),
    [((), "no text"), (("Loose words.",), "before the first"), (("Chapter 1: A",), "no sections")],
)
def test_unusable_pdfs_fail_loudly(tmp_path: Path, lines: tuple[str, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        extract(make_pdf(tmp_path / "bad.pdf", *lines))


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        read_lines(tmp_path / "nothing.pdf")
