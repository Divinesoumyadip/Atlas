import numpy as np
import pytest

from atlas.mastery.evaluate import expected_calibration_error, metrics
from atlas.mastery.features import NAMES, build_table, split_by_student
from atlas.mastery.models import calibrate, fit_boosting, fit_logistic
from atlas.mastery.simulate import Attempt, simulate


def test_simulation_is_reproducible() -> None:
    assert simulate(5, 3) == simulate(5, 3)
    assert simulate(5, 3) != simulate(5, 4)
    with pytest.raises(ValueError):
        simulate(0, 1)


def test_features_do_not_see_the_outcome_they_predict() -> None:
    attempts = simulate(20, 0)
    last = attempts[-1]
    flipped = [*attempts[:-1], Attempt(**{**vars(last), "correct": 1 - last.correct})]
    np.testing.assert_array_equal(build_table(attempts).x, build_table(flipped).x)


def test_a_student_is_in_exactly_one_split() -> None:
    table = build_table(simulate(50, 0))
    masks = split_by_student(table, 0)
    np.testing.assert_array_equal(sum(m.astype(int) for m in masks), 1)
    students = [set(table.student[m]) for m in masks]
    assert not (students[0] & students[1] or students[0] & students[2] or students[1] & students[2])
    assert table.x.shape[1] == len(NAMES)


def test_models_beat_the_base_rate_on_new_students() -> None:
    table = build_table(simulate(300, 1))
    train, valid, test = split_by_student(table, 1)
    base = metrics(table.y[test], np.full(test.sum(), table.y[train].mean()))
    logistic = fit_logistic(table, train, valid)
    for model in (
        logistic,
        fit_boosting(table, train, valid, 1),
        calibrate(logistic, table, valid),
    ):
        assert metrics(table.y[test], model(table.x[test]))["log_loss"] < base["log_loss"] - 0.05


def test_calibration_error() -> None:
    y = np.array([1, 0, 1, 0])
    assert expected_calibration_error(y, np.full(4, 0.5)) == 0
    assert expected_calibration_error(y, np.full(4, 1.0)) == 0.5
    with pytest.raises(ValueError):
        expected_calibration_error(y, np.array([0.5]))
