"""Questions and workings with known mistakes, for testing the checker and the OCR."""

import random
from dataclasses import dataclass

SKILLS = ("one_side", "both_sides", "brackets")


@dataclass(frozen=True)
class Working:
    skill: str
    question: str
    lines: list[str]
    mistake: str | None  # kind of the first wrong line
    wrong_at: int | None


def _lin(a: int, b: int) -> str:
    head = "x" if a == 1 else f"{a}x"
    return head + (f"{b:+d}" if b else "")


def working(rng: random.Random, skill: str, mistake: str | None = None) -> Working:
    """A full solution of one question, with at most one injected mistake."""
    if skill not in SKILLS:
        raise ValueError(f"unknown skill {skill}")
    a, x = rng.randint(3, 9), rng.choice([n for n in range(-9, 10) if n])
    b = rng.choice([n for n in range(-12, 13) if abs(n) > 1])
    if skill == "one_side":
        k, total = a, a * x + b
        question, lines = f"{_lin(a, b)}={total}", [f"{a}x={total - b}", f"x={x}"]
    elif skill == "both_sides":
        c = rng.randint(1, a - 2)
        k, total, d = a - c, (a - c) * x + b, (a - c) * x + b
        question = f"{_lin(a, b)}={_lin(c, d)}"
        lines = [f"{_lin(k, b)}={d}", f"{k}x={d - b}", f"x={x}"]
    else:
        total = a * (x + b)
        question = f"{a}(x{b:+d})={total}"
        k = a
        lines = [f"{_lin(a, a * b)}={total}", f"{a}x={total - a * b}", f"x={x}"]

    wrong_at = None
    if mistake == "sign":
        wrong_at = len(lines) - 2
        constant = a * b if skill == "brackets" else b
        lines[wrong_at] = f"{k}x={total + constant}"
    elif mistake == "bracket":
        if skill != "brackets":
            raise ValueError("bracket mistakes need a bracket")
        wrong_at = 0
        lines[0] = f"{_lin(a, b)}={total}"
    elif mistake == "arithmetic":
        wrong_at = len(lines) - 1
        lines[-1] = f"x={x + rng.choice([-2, -1, 1, 2])}"
    elif mistake is not None:
        raise ValueError(f"unknown mistake {mistake}")
    if wrong_at is not None:
        lines = lines[: wrong_at + 1]
    return Working(skill, question, lines, mistake, wrong_at)
