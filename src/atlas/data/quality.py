"""Checks that stop bad passages reaching students, including the arithmetic in examples."""

import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from atlas.data.chunk import Chunk
from atlas.maths.algebra import LinearEquation

TERM = re.compile(r"([+-]?)(\d*)([a-z]?)")
MARKED = re.compile(r"(Equation|Step|Answer): (.+?)\.(?=\s|$)")


@dataclass(frozen=True)
class Issue:
    chunk_id: str
    check: str
    detail: str


def parse_linear(text: str) -> tuple[LinearEquation, str]:
    """Parse "5x - 7 = 2x + 8". Brackets, fractions and two unknowns are refused."""
    sides = text.replace(" ", "").split("=")
    if len(sides) != 2:
        raise ValueError(f"not an equation: {text!r}")
    values, letters = [], set()
    for side in sides:
        slope, constant, position = Fraction(0), Fraction(0), 0
        while position < len(side):
            match = TERM.match(side, position)
            assert match  # every part of the pattern is optional
            sign, digits, letter = match.groups()
            if not (digits or letter) or (position and not sign):
                raise ValueError(f"cannot read {text!r}")
            value = Fraction(digits or 1) * (-1 if sign == "-" else 1)
            if letter:
                slope += value
                letters.add(letter)
            else:
                constant += value
            position = match.end()
        if not side:
            raise ValueError(f"empty side in {text!r}")
        values += [slope, constant]
    if len(letters) != 1:
        raise ValueError(f"need exactly one unknown in {text!r}")
    return LinearEquation(*values), letters.pop()


def check_examples(chunk: Chunk) -> tuple[int, list[Issue]]:
    """Every Step and Answer must keep the solution of its Equation."""
    issues: list[Issue] = []
    verified = 0
    current = None
    for kind, body in MARKED.findall(chunk.text):
        try:
            equation, letter = parse_linear(body)
        except ValueError as error:
            issues.append(Issue(chunk.id, "unreadable_example", str(error)))
            current = None
            continue
        if kind == "Equation":
            current = equation.solve(), letter
        elif current is None:
            issues.append(Issue(chunk.id, "step_without_equation", body))
        elif (equation.solve(), letter) != current:
            issues.append(Issue(chunk.id, "wrong_maths", f"{kind}: {body}"))
        else:
            verified += 1
    return verified, issues


def check(chunks: list[Chunk], min_words: int = 15, max_words: int = 200) -> list[Issue]:
    issues: list[Issue] = []
    texts = Counter(c.text for c in chunks)
    for c in chunks:
        if not min_words <= c.words <= max_words:
            issues.append(Issue(c.id, "length", f"{c.words} words"))
        if texts[c.text] > 1:
            issues.append(Issue(c.id, "duplicate", c.section))
        if re.search(r"[A-Za-z]- [a-z]|�|ATLAS Algebra \|", c.text):
            issues.append(Issue(c.id, "extraction_residue", c.text[:60]))
        if not (c.section_title and c.chapter_title and 1 <= c.page_start <= c.page_end):
            issues.append(Issue(c.id, "metadata", c.section))
        issues += check_examples(c)[1]
    return issues
