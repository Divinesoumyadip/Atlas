"""Answer by quoting the book. Every sentence shown is copied from a cited passage.

No language model writes anything, so nothing can be invented. The cost is that answers are
only as direct as the book's own sentences.
"""

import re
from dataclasses import dataclass

from atlas.tutor.retrieve import Index, content_words

# Chosen on eval/dev_questions.tsv by scripts/measure_p6.py.
THRESHOLD = 0.25
SENTENCE = re.compile(r"(?<=[.?!])\s+")
REFUSAL = "I can't find that in the book. Try other words, or ask your teacher."


@dataclass(frozen=True)
class Citation:
    sentence: str
    chunk_id: str
    section: str
    section_title: str
    page: int
    passage: str


@dataclass(frozen=True)
class Answer:
    found: bool
    text: str
    citations: tuple[Citation, ...] = ()


def answer(index: Index, question: str, threshold: float = THRESHOLD) -> Answer:
    if not question.strip() or len(question) > 500:
        raise ValueError("a question must be 1 to 500 characters")
    best = index.search(question, 1)[0]
    if index.coverage(question, best) < threshold:
        return Answer(False, REFUSAL)
    chunk = index.chunks[best]
    words = set(content_words(question))
    sentences = [s for s in SENTENCE.split(chunk.text.replace("\n\n", " ")) if s]
    score = [sum(index.idf.get(w, 0) for w in words & set(content_words(s))) for s in sentences]
    start = max(range(len(sentences)), key=lambda i: (score[i], -i))
    picked = sentences[start : start + 2]
    citations = tuple(
        Citation(s, chunk.id, chunk.section, chunk.section_title, chunk.page_start, chunk.text)
        for s in picked
    )
    return Answer(True, " ".join(picked), citations)
