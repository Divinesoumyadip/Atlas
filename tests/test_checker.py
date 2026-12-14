import random
from fractions import Fraction

import numpy as np
import pytest

from atlas.checker import difficulty, ocr
from atlas.checker.expr import Unsupported, parse
from atlas.checker.steps import check_working
from atlas.checker.synthetic import SKILLS, working


@pytest.mark.parametrize(
    ("text", "solution"),
    [("3x+2=14", 4), ("2(x-3)=8", 7), ("x/3+1=x/2", 6), ("-x=+5", -5), ("5=2*x", Fraction(5, 2)),
     ("2x+1=2x+3", "no solution"), ("2(x+3)=2x+6", "every number")],
)  # fmt: skip
def test_parser_solves(text: str, solution: object) -> None:
    assert parse(text).solution() == solution


@pytest.mark.parametrize(
    "text",
    ["x*x=4", "1/x=2", "x/0=1", "x+y=2", "3x", "3x=4=5", "(x=1", "x=1)", "x=#", "x=", "1" * 101],
)
def test_parser_refuses(text: str) -> None:
    with pytest.raises(Unsupported):
        parse(text)


def test_marks_and_reasons() -> None:
    marks = check_working("5x-7=2x+8", ["3x-7=8", "3x=1", "x=1/3", "x*x=1"])
    assert [m.correct for m in marks] == [True, False, False, None]
    assert [m.mistake for m in marks] == [None, "sign", "carried", None]
    assert check_working("3(x+4)=18", ["3x+4=18"])[0].mistake == "bracket"
    assert check_working("2x=8", ["x=5"])[0].mistake == "arithmetic"
    assert check_working("2x=8", ["3x+1=2"])[0].mistake == "other"
    assert check_working("2x=8", ["2x=9", "4x=18"])[1].mistake == "carried"
    with pytest.raises(Unsupported):
        check_working("x=1", ["x=1"] * 31)


@pytest.mark.parametrize("skill", SKILLS)
def test_generated_working_has_the_mistake_it_says(skill: str) -> None:
    rng = random.Random(0)
    for mistake in (None, "sign", "arithmetic"):
        for _ in range(50):
            w = working(rng, skill, mistake)
            wrong = [i for i, m in enumerate(check_working(w.question, w.lines)) if not m.correct]
            assert wrong == ([] if mistake is None else [w.wrong_at])
    for bad in (("nope", None), (skill, "nope")):
        with pytest.raises(ValueError):
            working(rng, *bad)


def test_bracket_mistake_needs_a_bracket() -> None:
    assert working(random.Random(0), "brackets", "bracket").wrong_at == 0
    with pytest.raises(ValueError):
        working(random.Random(0), "one_side", "bracket")


def test_difficulty_beats_guessing() -> None:
    model = difficulty.train(difficulty.simulated_questions(500, 0))
    test = difficulty.simulated_questions(300, 1)
    predicted = model.predict([difficulty.features(q) for q, _ in test])
    assert np.mean(predicted == [y for _, y in test]) > 0.7


def test_photo_reader_learns_and_segments() -> None:
    lines = ["3x+2=14", "x=4"]
    image = ocr.render(lines, "DejaVuSans")
    assert [len(t) for t in ocr.segment(image)] == [7, 3]
    model = ocr.train(per_font=150, epochs=3)
    read = ocr.read(model, image)
    assert [len(r) for r in read] == [7, 3]
    assert (
        sum(a == b for r, t in zip(read, lines, strict=True) for a, b in zip(r, t, strict=True))
        >= 6
    )
    with pytest.raises(FileNotFoundError):
        ocr.font("NoSuchFont", 10)
