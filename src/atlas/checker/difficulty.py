"""Rate a question easy or hard from what it looks like.

Trained on a simulated class, because there is no real answer data. It learns the pattern the
simulation plants, so it shows the method and nothing about real students.
"""

import math
import random
import re

from sklearn.linear_model import LogisticRegression

NAMES = ["negatives", "brackets", "division", "x_on_both_sides", "largest_number"]


def features(question: str) -> list[float]:
    left, _, right = question.partition("=")
    return [
        float(question.count("-")),
        float(question.count("(")),
        float(question.count("/")),
        float("x" in left and "x" in right),
        max((int(n) for n in re.findall(r"\d+", question)), default=0) / 10,
    ]


def simulated_questions(n: int, seed: int) -> list[tuple[str, int]]:
    """(question, 1 if hard). Each label comes from 30 noisy simulated attempts."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randint(2, 9), rng.choice([-1, 1]) * rng.randint(1, 30)
        c, d = rng.randint(1, 9), rng.randint(-40, 40)
        question = rng.choice(
            [f"{a}x{b:+d}={d}", f"{a}x{b:+d}={c}x{d:+d}", f"{a}(x{b:+d})={d}", f"x/{a}{b:+d}={d}"]
        )
        f = features(question)
        logit = 1.8 - 0.5 * f[0] - 1.0 * f[1] - 1.2 * f[2] - 1.0 * f[3] - 0.2 * f[4]
        p = 1 / (1 + math.exp(-logit))
        out.append((question, int(sum(rng.random() < p for _ in range(30)) < 15)))
    return out


def train(data: list[tuple[str, int]]) -> LogisticRegression:
    return LogisticRegression(max_iter=1000).fit(
        [features(q) for q, _ in data], [y for _, y in data]
    )
