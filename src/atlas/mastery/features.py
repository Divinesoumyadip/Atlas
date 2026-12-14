"""Features built only from what happened before each attempt, so nothing leaks."""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from atlas.mastery.simulate import SKILLS, Attempt

NAMES = (
    [f"skill_{s}" for s in SKILLS]
    + ["level", "skill_tries", "skill_right", "skill_wrong", "skill_rate"]
    + ["all_tries", "all_rate", "last_1", "last_3_mean", "gap"]
)


@dataclass
class _History:
    total: int = 0
    right: int = 0
    by_skill: defaultdict[int, list[tuple[int, int]]] = field(
        default_factory=lambda: defaultdict(list)
    )  # skill -> (position, correct)


@dataclass(frozen=True)
class Table:
    x: NDArray[np.float64]
    y: NDArray[np.int64]
    student: NDArray[np.int64]
    position: NDArray[np.int64]  # how many attempts the student had made before this one
    true_p: NDArray[np.float64]


def build_table(attempts: list[Attempt]) -> Table:
    """Attempts must be in time order within each student."""
    histories: defaultdict[int, _History] = defaultdict(_History)
    rows, positions = [], []
    for a in attempts:
        h = histories[a.student]
        past = h.by_skill[a.skill]
        right = sum(c for _, c in past)
        recent = [c for _, c in past[-3:]]
        rows.append(
            [float(a.skill == i) for i in range(len(SKILLS))]
            + [
                a.level,
                len(past),
                right,
                len(past) - right,
                (right + 1) / (len(past) + 2),
                h.total,
                (h.right + 1) / (h.total + 2),
                past[-1][1] if past else 0.5,
                sum(recent) / len(recent) if recent else 0.5,
                h.total - past[-1][0] if past else -1,
            ]
        )
        positions.append(h.total)
        past.append((h.total, a.correct))  # updated only after the row is built
        h.total += 1
        h.right += a.correct
    return Table(
        np.array(rows, dtype=np.float64),
        np.array([a.correct for a in attempts], dtype=np.int64),
        np.array([a.student for a in attempts], dtype=np.int64),
        np.array(positions, dtype=np.int64),
        np.array([a.true_p for a in attempts], dtype=np.float64),
    )


def split_by_student(table: Table, seed: int) -> tuple[NDArray[np.bool_], ...]:
    """Row masks for train, validation and test (60/20/20). A student is in only one."""
    ids = np.random.default_rng(seed).permutation(np.unique(table.student))
    a, b = int(0.6 * len(ids)), int(0.8 * len(ids))
    return tuple(np.isin(table.student, part) for part in (ids[:a], ids[a:b], ids[b:]))
