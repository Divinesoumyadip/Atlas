"""ATLAS-Bench: a fixed, hashed set of marking cases that any checker can be scored on."""

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from atlas.checker.synthetic import SKILLS, working

Verdicts = Callable[[str, list[str]], list[bool]]


def make(n: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    cases = []
    for i in range(n):
        skill = SKILLS[i % len(SKILLS)]
        cases.append(asdict(working(rng, skill, rng.choice([None, "sign", "arithmetic"]))))
    return cases


def write(cases: list[dict[str, object]], path: Path) -> str:
    body = "".join(json.dumps(c, sort_keys=True) + "\n" for c in cases)
    path.write_text(body)
    return hashlib.sha256(body.encode()).hexdigest()[:12]


def evaluate(path: Path, checker: Verdicts) -> float:
    """Share of cases where every line gets the right verdict."""
    right = total = 0
    for line in path.read_text().splitlines():
        case = json.loads(line)
        truth = [i != case["wrong_at"] for i in range(len(case["lines"]))]
        right += checker(case["question"], case["lines"]) == truth
        total += 1
    return right / total
