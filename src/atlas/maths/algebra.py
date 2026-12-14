"""Exact solving of one-variable linear equations, ax + b = cx + d.

This is the seed of the P5 step checker: a step is valid when it keeps the solution set.
Fractions keep the arithmetic exact, so 1/3 is never marked wrong by rounding.
"""

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction


class Special(Enum):
    NO_SOLUTION = "no solution"
    EVERY_NUMBER = "every number"


Solution = Fraction | Special


@dataclass(frozen=True)
class LinearEquation:
    """ax + b = cx + d."""

    a: Fraction
    b: Fraction
    c: Fraction
    d: Fraction

    @classmethod
    def of(cls, a: int | str, b: int | str, c: int | str, d: int | str) -> "LinearEquation":
        """Build from whole numbers or strings such as "2/3". Floats are refused."""
        values = (a, b, c, d)
        if any(isinstance(v, float) for v in values):
            raise TypeError("use whole numbers or strings like '1/3', not floats")
        return cls(*(Fraction(v) for v in values))

    def solve(self) -> Solution:
        slope, constant = self.a - self.c, self.d - self.b
        if slope:
            return constant / slope
        return Special.EVERY_NUMBER if constant == 0 else Special.NO_SOLUTION


def step_keeps_solution(before: LinearEquation, after: LinearEquation) -> bool:
    """True when both equations have exactly the same solutions."""
    return before.solve() == after.solve()
