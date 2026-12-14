"""Pack paragraphs into passages that can be cited, and give the set a version."""

import hashlib
import json
from dataclasses import asdict, dataclass

from atlas.data.extract import Section

PIPELINE_VERSION = "1"


@dataclass(frozen=True)
class Chunk:
    id: str
    book: str
    chapter: int
    chapter_title: str
    section: str
    section_title: str
    page_start: int
    page_end: int
    text: str

    @property
    def words(self) -> int:
        return len(self.text.split())


def chunk_sections(
    book: str, sections: list[Section], max_words: int = 120, min_words: int = 30
) -> list[Chunk]:
    """Whole paragraphs only, never across a section, up to max_words where possible.

    A worked example is one paragraph, so it is never cut in half.
    """
    if max_words < 1:
        raise ValueError("max_words must be positive")
    chunks: list[Chunk] = []
    for s in sections:
        groups: list[list[int]] = []
        size = 0
        for i, paragraph in enumerate(s.paragraphs):
            words = len(paragraph.text.split())
            if not groups or size + words > max_words:
                groups.append([])
                size = 0
            groups[-1].append(i)
            size += words
        # A very short tail reads badly on its own, so it joins the passage before it.
        if len(groups) > 1 and size < min_words:
            tail = groups.pop()
            groups[-1] += tail
        for group in groups:
            parts = [s.paragraphs[i] for i in group]
            text = "\n\n".join(p.text for p in parts)
            key = f"{book}|{s.number}|{text}".encode()
            chunks.append(
                Chunk(
                    hashlib.sha256(key).hexdigest()[:16],
                    book,
                    s.chapter,
                    s.chapter_title,
                    s.number,
                    s.title,
                    parts[0].page_start,
                    parts[-1].page_end,
                    text,
                )
            )
    return chunks


def data_version(chunks: list[Chunk]) -> str:
    """The same passages from the same pipeline always give the same version."""
    payload = json.dumps([PIPELINE_VERSION, [asdict(c) for c in chunks]], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]
