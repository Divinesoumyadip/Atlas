"""P0 measured results: how close our maths is to the reference, and where it breaks.

Writes results/p0.json with the config, seed, versions and metrics.
"""

import json
import platform
from pathlib import Path

import numpy as np

from atlas.maths.calculus import gradient_check
from atlas.maths.linalg import solve, svd

SEED = 20261214
SYSTEMS = 500
SIZE = 30


def relative_error(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


def main() -> None:
    rng = np.random.default_rng(SEED)
    solve_errors, svd_errors = [], []
    for _ in range(SYSTEMS):
        a, x = rng.normal(size=(SIZE, SIZE)), rng.normal(size=SIZE)
        solve_errors.append(relative_error(solve(a, a @ x), x))
    for _ in range(50):
        a = rng.normal(size=(SIZE, 10))
        u, s, vt = svd(a)
        svd_errors.append(relative_error((u * s) @ vt, a))

    # Failure case: Hilbert matrices are ill-conditioned, so the true answer is lost.
    hilbert = {}
    for n in (4, 8, 12):
        i = np.arange(n)
        h = 1.0 / (i[:, None] + i[None, :] + 1)
        truth = np.ones(n)
        got = solve(h, h @ truth)
        hilbert[str(n)] = {
            "condition_number": float(np.linalg.cond(h)),
            "relative_error": relative_error(got, truth),
            "relative_residual": relative_error(h @ got, h @ truth),
        }

    point = rng.normal(size=5)
    metrics = {
        "solve_median_relative_error": float(np.median(solve_errors)),
        "solve_worst_relative_error": max(solve_errors),
        "svd_worst_reconstruction_error": max(svd_errors),
        "gradient_check_error": gradient_check(
            lambda v: float(np.sum(np.sin(v) ** 2)), lambda v: np.sin(2 * v), point
        ),
        "hilbert_failure_case": hilbert,
    }
    report = {
        "config": {"seed": SEED, "systems": SYSTEMS, "size": SIZE},
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
        "data_version": "none (generated from the seed)",
        "metrics": metrics,
    }
    out = Path(__file__).resolve().parents[1] / "results" / "p0.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
