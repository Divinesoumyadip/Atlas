"""Mark each line of working with a tick or a cross and a short reason.

Marking is exact algebra: a line is right when it has the same solution as the question.
The reason for a mistake is a best guess from a few common slips.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass

from atlas.checker.expr import Equation, Unsupported, parse

NOTES = {
    "sign": "A term changed sign. When you move it across, do the same thing to both sides.",
    "bracket": "Multiply every term inside the bracket, not only the first one.",
    "arithmetic": "Check the arithmetic on this line.",
    "other": "This line does not have the same solution as the question.",
}
BRACKET = re.compile(r"(-?\d+)\(([a-z])([+-])(\d+)\)")


@dataclass(frozen=True)
class Mark:
    line: str
    correct: bool | None  # None means "cannot check"
    note: str
    mistake: str | None = None


def _same(line: str, equation: Equation) -> bool:
    try:
        other = parse(line)
    except Unsupported:
        return False
    return (other.left, other.right) == (equation.left, equation.right)


def _sign_slips(previous: str) -> Iterator[str]:
    """Versions of the previous line with one constant moved without changing its sign."""
    left, right = previous.replace(" ", "").split("=")
    for a, b, swap in ((left, right, False), (right, left, True)):
        for term in re.finditer(r"([+-])(\d+)(?![\da-z(])", a):
            rest = a[: term.start()] + a[term.end() :]
            moved = f"{b}{term[1]}{term[2]}"
            yield f"{moved}={rest}" if swap else f"{rest}={moved}"


def diagnose(previous: str, line: str) -> str:
    try:
        written = parse(line)
        for slip in _sign_slips(previous):
            if written.solution() == parse(slip).solution():
                return "sign"
        for m in BRACKET.finditer(previous.replace(" ", "")):
            k, letter, sign, n = m.groups()
            wrong = previous.replace(" ", "").replace(m[0], f"{k}{letter}{sign}{n}")
            if _same(line, parse(wrong)):
                return "bracket"
        before = parse(previous)
        if re.fullmatch(r"[a-z]=-?\d+", line.replace(" ", "")) and not before.right.slope:
            return "arithmetic"  # the last step: a division done wrong
        parts = [
            (e.left.slope, e.left.constant, e.right.slope, e.right.constant)
            for e in (before, written)
        ]
        if sum(x != y for x, y in zip(*parts, strict=True)) == 1:
            return "arithmetic"
    except (Unsupported, ValueError):
        pass
    return "other"


def check_working(question: str, lines: list[str]) -> list[Mark]:
    """Raises Unsupported when the question itself cannot be checked."""
    if len(lines) > 30:
        raise Unsupported("send at most 30 lines")
    target = parse(question).solution()
    marks: list[Mark] = []
    previous = question
    for line in (x.strip() for x in lines if x.strip()):
        try:
            solution = parse(line).solution()
        except Unsupported as problem:
            marks.append(Mark(line, None, f"I could not check this line: {problem}."))
            continue
        if solution == target:
            marks.append(Mark(line, True, "Correct."))
        elif marks and marks[-1].correct is False and solution == parse(previous).solution():
            marks.append(Mark(line, False, "Follows from the mistake above.", "carried"))
        else:
            kind = diagnose(previous, line)
            marks.append(Mark(line, False, NOTES[kind], kind))
        previous = line
    return marks
