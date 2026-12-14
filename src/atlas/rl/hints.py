"""Choose a hint after a mistake, learned on a simulated student.

The success chances below are invented. The experiment shows that the learning loop finds a
good policy, not which hints help real children.
"""

import numpy as np
from numpy.typing import NDArray

MISTAKES = ("sign", "bracket", "arithmetic")
HINTS = ("state_rule", "worked_example", "substitute_back", "arrows")
# chance the next try is right: row = mistake, column = hint
SUCCESS = np.array([[0.55, 0.45, 0.30, 0.25], [0.30, 0.45, 0.20, 0.65], [0.20, 0.30, 0.70, 0.15]])
MAX_TRIES = 3
HINT_COST = 0.1
Table = NDArray[np.float64]


def step(mistake: int, hint: int, used: int, rng: np.random.Generator) -> tuple[float, int]:
    """Reward and the new bit mask of hints used. A repeated hint helps half as much."""
    p = SUCCESS[mistake, hint] * (0.5 if used >> hint & 1 else 1.0)
    solved = rng.random() < p
    return float(solved) - HINT_COST, -1 if solved else used | 1 << hint


def q_learning(episodes: int, seed: int, rate: float = 0.05, explore: float = 0.1) -> Table:
    """Tabular Q-learning. State: (mistake, hints already used). Action: hint."""
    rng = np.random.default_rng(seed)
    q = np.zeros((len(MISTAKES), 2 ** len(HINTS), len(HINTS)))
    for _ in range(episodes):
        mistake, used = int(rng.integers(len(MISTAKES))), 0
        for attempt in range(MAX_TRIES):
            greedy = int(q[mistake, used].argmax())
            hint = int(rng.integers(len(HINTS))) if rng.random() < explore else greedy
            reward, after = step(mistake, hint, used, rng)
            last = after < 0 or attempt == MAX_TRIES - 1
            target = reward + (0.0 if last else q[mistake, after].max())
            q[mistake, used, hint] += rate * (target - q[mistake, used, hint])
            if last:
                break
            used = after
    return q


def bandit(episodes: int, seed: int, explore: float = 0.1) -> Table:
    """Contextual epsilon-greedy bandit: one value per (mistake, hint), ignoring history."""
    rng = np.random.default_rng(seed)
    value = np.zeros((len(MISTAKES), len(HINTS)))
    count = np.zeros_like(value)
    for _ in range(episodes):
        m = int(rng.integers(len(MISTAKES)))
        greedy = int(value[m].argmax())
        h = int(rng.integers(len(HINTS))) if rng.random() < explore else greedy
        reward, _ = step(m, h, 0, rng)
        count[m, h] += 1
        value[m, h] += (reward - value[m, h]) / count[m, h]
    return value


def expected_return(choose: object, mistake: int, used: int = 0, attempt: int = 0) -> float:
    """Exact value of a policy, by walking every outcome. choose(mistake, used) -> hint."""
    hint = choose(mistake, used)  # type: ignore[operator]
    p = SUCCESS[mistake, hint] * (0.5 if used >> hint & 1 else 1.0)
    value = float(p) - HINT_COST
    if attempt < MAX_TRIES - 1:
        value += (1 - p) * expected_return(choose, mistake, used | 1 << hint, attempt + 1)
    return float(value)


def optimal_return(mistake: int, used: int = 0, attempt: int = 0) -> float:
    """Dynamic programming over the known probabilities: the best any policy can do."""
    best = -np.inf
    for hint in range(len(HINTS)):
        p = SUCCESS[mistake, hint] * (0.5 if used >> hint & 1 else 1.0)
        value = p - HINT_COST
        if attempt < MAX_TRIES - 1:
            value += (1 - p) * optimal_return(mistake, used | 1 << hint, attempt + 1)
        best = max(best, value)
    return float(best)
