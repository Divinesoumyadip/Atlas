"""Synthetic students. No real student data is used anywhere.

The hidden process (ability, per-skill mastery that grows with practice, guessing and
slips) is deliberately not the form of any model we fit.
"""

from dataclasses import dataclass

import numpy as np

SKILLS = ("expressions", "one_side", "both_sides", "inequalities", "graphs", "systems")


@dataclass(frozen=True)
class Attempt:
    student: int
    skill: int
    level: int  # 1 easy, 2 medium, 3 hard, as a teacher would label it
    correct: int
    true_p: float  # known only because this is a simulation; never a feature


def simulate(students: int, seed: int) -> list[Attempt]:
    if students < 1:
        raise ValueError("need at least one student")
    rng = np.random.default_rng(seed)
    attempts: list[Attempt] = []
    for student in range(students):
        ability = rng.normal(0, 0.8)
        mastery = ability + rng.normal(-0.5, 0.8, len(SKILLS))
        rate = rng.lognormal(np.log(0.15), 0.6)
        skill = int(rng.integers(len(SKILLS)))
        for _ in range(int(rng.integers(20, 81))):
            if rng.random() < 0.2:  # students work in runs on one skill, then move
                skill = int(rng.integers(len(SKILLS)))
            level = int(rng.integers(1, 4))
            difficulty = 0.9 * (level - 2) + rng.normal(0, 0.4)
            p = 0.15 + 0.77 / (1 + np.exp(-1.7 * (mastery[skill] - difficulty)))
            correct = int(rng.random() < p)
            attempts.append(Attempt(student, skill, level, correct, float(p)))
            mastery[skill] += rate * (1.0 if correct else 0.6) * max(0.0, 1 - mastery[skill] / 3)
    return attempts
