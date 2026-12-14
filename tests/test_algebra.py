from fractions import Fraction

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from atlas.maths.algebra import LinearEquation, Special, step_keeps_solution

eq = LinearEquation.of
small = st.integers(-50, 50)


def test_solves_a_textbook_equation() -> None:
    # 5x - 7 = 2x + 8  ->  x = 5
    assert eq(5, -7, 2, 8).solve() == 5


def test_correct_step_is_accepted() -> None:
    # 5x - 7 = 2x + 8  ->  3x - 7 = 8
    assert step_keeps_solution(eq(5, -7, 2, 8), eq(3, -7, 0, 8))


def test_sign_error_is_caught() -> None:
    # Common mistake: moving -7 across without changing its sign.
    assert not step_keeps_solution(eq(3, -7, 0, 8), eq(3, 0, 0, 1))


def test_thirds_are_exact() -> None:
    assert eq("1/3", 0, 0, 1).solve() == 3
    assert eq(3, 0, 0, 1).solve() == Fraction(1, 3)


def test_special_cases() -> None:
    assert eq(2, 1, 2, 3).solve() is Special.NO_SOLUTION
    assert eq(2, 6, 2, 6).solve() is Special.EVERY_NUMBER


def test_floats_are_refused() -> None:
    with pytest.raises(TypeError):
        LinearEquation.of(0.1, 0, 0, 1)  # type: ignore[arg-type]


@given(small, small, small, small, small)
def test_adding_the_same_to_both_sides_keeps_the_solution(
    a: int, b: int, c: int, d: int, k: int
) -> None:
    assert step_keeps_solution(eq(a, b, c, d), eq(a, b + k, c, d + k))


@given(small, small, small, small)
def test_solution_satisfies_the_equation(a: int, b: int, c: int, d: int) -> None:
    assume(a != c)
    x = eq(a, b, c, d).solve()
    assert isinstance(x, Fraction)
    assert a * x + b == c * x + d
