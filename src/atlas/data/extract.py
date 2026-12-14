"""Turn a textbook PDF into sections of clean paragraphs.

Assumes one column of real text (not scans) with headings written as "Chapter N: Title"
and "N.M Title".
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

CHAPTER = re.compile(r"^Chapter (\d+): (.+)$")
SECTION = re.compile(r"^(\d+\.\d+) ([A-Z].*)$")
MAX_BYTES = 50_000_000


@dataclass(frozen=True)
class Line:
    page: int
    y: float
    size: float
    text: str


@dataclass
class Paragraph:
    text: str
    page_start: int
    page_end: int


@dataclass
class Section:
    chapter: int
    chapter_title: str
    number: str
    title: str
    paragraphs: list[Paragraph] = field(default_factory=list)


def read_lines(path: Path) -> list[list[Line]]:
    """Text lines of each page, top to bottom."""
    if not path.is_file() or path.stat().st_size > MAX_BYTES:
        raise ValueError(f"{path} is not a file under {MAX_BYTES} bytes")
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        rows: dict[float, list[tuple[float, str, float]]] = {}

        def visit(text: str, cm: Any, tm: Any, font: Any, size: float, rows: Any = rows) -> None:
            if text.strip():
                rows.setdefault(round(tm[5], 1), []).append((tm[4], text.strip("\n"), size))

        page.extract_text(visitor_text=visit)
        lines = []
        for y in sorted(rows, reverse=True):
            parts = sorted(rows[y])
            text = "".join(p[1] for p in parts).strip()
            lines.append(Line(number, y, parts[0][2], text))
        if not lines:
            raise ValueError(f"page {number} of {path.name} has no text; scans need OCR (P5)")
        pages.append(lines)
    return pages


def _shape(text: str) -> str:
    return re.sub(r"\d+", "#", text)


def drop_furniture(pages: list[list[Line]]) -> list[Line]:
    """Remove running headers and page numbers: edge lines that repeat on most pages."""
    edges = Counter(s for p in pages for s in {_shape(p[0].text), _shape(p[-1].text)})
    repeated = {s for s, n in edges.items() if n >= max(2, len(pages) // 2 + 1)}
    return [
        line
        for p in pages
        for i, line in enumerate(p)
        if not (i in (0, len(p) - 1) and _shape(line.text) in repeated)
    ]


def join_lines(lines: list[str], vocabulary: set[str]) -> str:
    """Join wrapped lines, undoing hyphenation.

    A trailing hyphen is kept only if the hyphenated word is seen elsewhere and the joined
    word is not. A real compound that appears just once, at a line end, will be merged.
    """
    text = lines[0]
    for nxt in lines[1:]:
        head = re.search(r"([A-Za-z]+)-$", text)
        tail = re.match(r"[a-z]+", nxt)
        if head and tail:
            joined = (head[1] + tail[0]).lower()
            compound = f"{head[1]}-{tail[0]}".lower()
            keep = compound in vocabulary and joined not in vocabulary
            text = (text if keep else text[:-1]) + nxt
        else:
            text = f"{text} {nxt}"
    return text


def extract(path: Path, line_gap: float = 17.0) -> list[Section]:
    """Sections in reading order, with the pages each paragraph came from."""
    lines = drop_furniture(read_lines(path))
    vocabulary = {
        w.lower() for line in lines for w in re.findall(r"[A-Za-z]+(?:-[a-z]+)*", line.text)
    }

    blocks: list[list[Line]] = []
    for line in lines:
        previous = blocks[-1][-1] if blocks else None
        if previous is None or line.size != previous.size:
            new = True
        elif line.page == previous.page:
            new = previous.y - line.y > line_gap
        else:  # across a page break, a finished sentence ends the paragraph
            new = previous.text.endswith((".", "?", "!"))
        if new:
            blocks.append([line])
        else:
            blocks[-1].append(line)

    sections: list[Section] = []
    chapter: tuple[int, str] | None = None
    for block in blocks:
        text = join_lines([line.text for line in block], vocabulary)
        if match := CHAPTER.match(text):
            chapter = int(match[1]), match[2]
        elif (match := SECTION.match(text)) and chapter and block[0].size > 11.5:
            sections.append(Section(*chapter, match[1], match[2]))
        elif sections:
            sections[-1].paragraphs.append(Paragraph(text, block[0].page, block[-1].page))
        else:
            raise ValueError(f"text before the first section heading: {text[:60]!r}")
    if not sections:
        raise ValueError(f"no sections found in {path.name}")
    return sections
