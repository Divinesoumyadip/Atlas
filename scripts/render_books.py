"""Typeset content/*.md as textbook-like PDFs in data/pdf.

The PDFs have running headers, page numbers, narrow lines, hyphenated words and paragraphs
that cross pages, so the extractor has real layout problems to undo.
"""

from pathlib import Path

from reportlab.lib.pagesizes import A5  # type: ignore[import-untyped]
from reportlab.pdfbase.pdfmetrics import stringWidth  # type: ignore[import-untyped]
from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = A5
MARGIN, LEADING, FONT, SIZE = 50, 15, "Times-Roman", 11


def wrap(text: str, width: float, size: float = SIZE) -> list[str]:
    """Greedy line breaking that splits a long word when a good part of it still fits."""
    lines: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if stringWidth(candidate, FONT, size) <= width:
            line = candidate
            continue
        if word.isalpha() and len(word) >= 8:
            for cut in range(len(word) - 3, 2, -1):
                head = f"{line} {word[:cut]}-".strip()
                if stringWidth(head, FONT, size) <= width:
                    lines.append(head)
                    line = word[cut:]
                    break
            else:
                lines.append(line)
                line = word
        else:
            lines.append(line)
            line = word
    return [*lines, line]


def render(source: Path, target: Path) -> None:
    blocks = [b.strip() for b in source.read_text().split("\n") if b.strip()]
    title = blocks[0].lstrip("# ")
    canvas = Canvas(str(target), pagesize=A5, invariant=1)
    page, y = 1, HEIGHT - MARGIN - 20

    def furniture() -> None:
        canvas.setFont(FONT, 8)
        canvas.drawString(MARGIN, HEIGHT - 30, f"ATLAS Algebra | {title}")
        canvas.drawCentredString(WIDTH / 2, 25, str(page))

    def put(line: str, size: float) -> None:
        nonlocal page, y
        if y < MARGIN:
            furniture()
            canvas.showPage()
            page, y = page + 1, HEIGHT - MARGIN - 20
        canvas.setFont(FONT, size)
        canvas.drawString(MARGIN, y, line)
        y -= LEADING

    for block in blocks:
        heading = block.startswith("#")
        size = 13 if heading else SIZE
        if heading and y < MARGIN + 4 * LEADING:
            y = 0  # never leave a heading alone at the foot of a page
        for line in wrap(block.lstrip("# "), WIDTH - 2 * MARGIN, size):
            put(line, size)
        y -= LEADING * 0.8
    furniture()
    canvas.save()


def render_all(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    targets = []
    for source in sorted((ROOT / "content").glob("ch*.md")):
        targets.append(out / f"{source.stem}.pdf")
        render(source, targets[-1])
    return targets


if __name__ == "__main__":
    print(*render_all(ROOT / "data" / "pdf"), sep="\n")
