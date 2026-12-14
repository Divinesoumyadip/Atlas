"""Generated algebra solutions with exact answers. No real student work is involved.

A document is the problem line followed by the solution lines:
    5x-7=2x+8
    3x-7=8
    3x=15
    x=5
"""

import random

Problem = tuple[int, int, int, int]  # ax + b = cx + d


def _term(a: int) -> str:
    return "x" if a == 1 else f"{a}x"


def _with(a: int, b: int) -> str:
    return _term(a) + (f"{b:+d}" if b else "")


def prompt(p: Problem) -> str:
    a, b, c, d = p
    return f"{_with(a, b)}={_with(c, d)}\n"


def solution(p: Problem, steps: bool) -> str:
    a, b, c, d = p
    answer = f"x={(d - b) // (a - c)}\n"
    if not steps:
        return answer
    k = a - c
    return f"{_with(k, b)}={d}\n{_term(k)}={d - b}\n{answer}"


def problems(n: int, seed: int, max_a: int = 9, max_x: int = 9, max_b: int = 20) -> list[Problem]:
    """n different equations with a whole-number solution and a > c >= 1."""
    rng = random.Random(seed)
    found: dict[Problem, None] = {}
    for _ in range(50 * n):
        a = rng.randint(2, max_a)
        c = rng.randint(1, a - 1)
        x, b = rng.randint(-max_x, max_x), rng.randint(-max_b, max_b)
        found[(a, b, c, (a - c) * x + b)] = None
        if len(found) == n:
            return list(found)
    raise ValueError(f"could not make {n} different problems in this range")


def splits(seed: int, train: int, test: int) -> dict[str, list[Problem]]:
    """Train and test share no equation. "harder" uses numbers beyond the training range."""
    everything = problems(train + 2 * test, seed)
    seen = set(everything)
    harder = [p for p in problems(3 * test, seed + 1, 15, 20, 40) if p not in seen and p[0] > 9]
    return {
        "train": everything[:train],
        "valid": everything[train : train + test],
        "test": everything[train + test :],
        "harder": harder[:test],
    }
