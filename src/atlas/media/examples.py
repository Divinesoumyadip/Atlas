"""Worked examples from templates, each line verified by the checker before it is shown."""

import random

from atlas.checker.steps import check_working
from atlas.checker.synthetic import working

FIRST = {
    "one_side": "Undo the number added to x.",
    "both_sides": "Gather the x terms on one side.",
    "brackets": "Multiply every term inside the bracket.",
}


def worked_example(skill: str, seed: int) -> dict[str, object]:
    w = working(random.Random(seed), skill)
    if not all(m.correct for m in check_working(w.question, w.lines)):
        raise AssertionError(f"generated a wrong example for {w.question}")
    notes = [FIRST[skill], "Collect the numbers on the other side.", "Divide to get x alone."]
    return {
        "question": w.question,
        "steps": list(zip(w.lines, notes[-len(w.lines) :], strict=True)),
    }
