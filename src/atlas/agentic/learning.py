"""Learning from feedback, and an environment for training which tool to use."""

import numpy as np


class HintChooser:
    """Thompson sampling: keeps trying hint styles, favouring those that have helped."""

    def __init__(self, styles: list[str], seed: int = 0) -> None:
        if not styles:
            raise ValueError("need at least one style")
        self.styles = styles
        self.wins = dict.fromkeys(styles, 1.0)
        self.losses = dict.fromkeys(styles, 1.0)
        self.rng = np.random.default_rng(seed)

    def choose(self) -> str:
        return max(self.styles, key=lambda s: self.rng.beta(self.wins[s], self.losses[s]))

    def feedback(self, style: str, helped: bool) -> None:
        (self.wins if helped else self.losses)[style] += 1


class ToolEnv:
    """reset() gives a kind of message; step(tool) pays 1 for the right tool, minus its cost."""

    KINDS = ("question", "working", "distress")
    TOOLS = ("search", "check", "support")
    COST = (0.1, 0.05, 0.0)

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.kind = 0

    def reset(self) -> int:
        self.kind = int(self.rng.choice(3, p=[0.45, 0.45, 0.1]))
        return self.kind

    def step(self, tool: int) -> float:
        return float(tool == self.kind) - self.COST[tool]


def q_route(env: ToolEnv, episodes: int, epsilon: float = 0.1) -> np.ndarray:
    q = np.zeros((3, 3))
    count = np.zeros((3, 3))
    for _ in range(episodes):
        state = env.reset()
        action = int(env.rng.integers(3)) if env.rng.random() < epsilon else int(q[state].argmax())
        count[state, action] += 1
        q[state, action] += (env.step(action) - q[state, action]) / count[state, action]
    return q
