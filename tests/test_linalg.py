import numpy as np
import pytest

from atlas.maths.linalg import cosine_similarity, least_squares, pca, solve, svd


def test_solve_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 20):
        a, b = rng.normal(size=(n, n)), rng.normal(size=n)
        np.testing.assert_allclose(solve(a, b), np.linalg.solve(a, b), rtol=1e-9)


def test_solve_needs_pivoting_and_does_not_change_inputs() -> None:
    a = np.array([[0.0, 1.0], [1.0, 0.0]])
    b = np.array([2.0, 3.0])
    np.testing.assert_allclose(solve(a, b), [3.0, 2.0])
    np.testing.assert_array_equal(a, [[0, 1], [1, 0]])
    np.testing.assert_array_equal(b, [2, 3])


@pytest.mark.parametrize(
    ("matrix", "rhs"),
    [
        ([[1, 2], [2, 4]], [1, 2]),  # singular
        ([[1, 2]], [1]),  # not square
        ([[1, 0], [0, 1]], [1]),  # wrong length
        ([[np.nan]], [1]),
        ([], []),
    ],
)
def test_solve_rejects_bad_input(matrix: list[list[float]], rhs: list[float]) -> None:
    with pytest.raises(ValueError):
        solve(matrix, rhs)


def test_svd_rebuilds_the_matrix() -> None:
    a = np.random.default_rng(1).normal(size=(8, 5))
    u, s, vt = svd(a)
    np.testing.assert_allclose(u @ np.diag(s) @ vt, a, atol=1e-12)
    np.testing.assert_allclose(s, np.linalg.svd(a, compute_uv=False), rtol=1e-12)


def test_svd_of_rank_deficient_matrix() -> None:
    _, s, _ = svd([[1, 2], [2, 4], [3, 6]])
    assert s[1] == 0


def test_svd_limits() -> None:
    with pytest.raises(ValueError):
        svd([[1, 2]])
    with pytest.raises(RuntimeError):
        svd(np.random.default_rng(2).normal(size=(6, 6)), max_sweeps=1)


def test_least_squares_fits_a_line() -> None:
    # y = 2x + 1
    np.testing.assert_allclose(least_squares([[0, 1], [1, 1], [2, 1]], [1, 3, 5]), [2, 1])
    with pytest.raises(ValueError):
        least_squares([[1], [2]], [1])


def test_pca_finds_the_direction_of_a_line() -> None:
    t = np.arange(10.0)
    directions, variance = pca(np.column_stack([t, 2 * t]), k=1)
    np.testing.assert_allclose(np.abs(directions[0]), np.array([1, 2]) / np.sqrt(5))
    np.testing.assert_allclose(variance[0], 5 * t.var(ddof=1))
    with pytest.raises(ValueError):
        pca([[1.0, 2.0]], k=1)


def test_cosine_similarity() -> None:
    assert cosine_similarity([1, 0], [0, 1]) == 0
    assert cosine_similarity([1, 1], [2, 2]) == pytest.approx(1)
    for u, v in (([0, 0], [1, 1]), ([1], [1, 2])):
        with pytest.raises(ValueError):
            cosine_similarity(u, v)
