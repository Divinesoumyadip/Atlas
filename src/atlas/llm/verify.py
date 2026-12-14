"""A verifier that knows algebra: rewards each correct line, and picks among candidates."""

from atlas.checker.expr import Unsupported
from atlas.checker.steps import check_working
from atlas.llm.data import Problem, prompt


def process_reward(problem: Problem, output: str) -> float:
    """Share of written lines that keep the solution (a process reward, not just the answer)."""
    lines = output.strip().split("\n")[:30]
    try:
        marks = check_working(prompt(problem).strip(), lines)
    except (Unsupported, ValueError):
        return 0.0
    return sum(m.correct is True for m in marks) / len(marks) if marks else 0.0


def solves(problem: Problem, output: str) -> bool:
    """Does the last line's answer satisfy the question? Needs no answer key."""
    a, b, c, d = problem
    last = output.strip().split("\n")[-1]
    value = last.removeprefix("x=")
    if not last.startswith("x=") or not value.lstrip("-").isdigit():
        return False
    return a * int(value) + b == c * int(value) + d


def choose(problem: Problem, candidates: list[str]) -> str:
    """Test-time search: a candidate that verifies wins, else the one with the best lines."""
    if not candidates:
        raise ValueError("nothing to choose from")
    return max(candidates, key=lambda o: (solves(problem, o), process_reward(problem, o)))
