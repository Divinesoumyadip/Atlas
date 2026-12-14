"""The agent loop: think, act, observe, with limits, approval, retries, checkpoints and traces.

The "thinking" is a policy function. ATLAS has no large model, so policies are rules or learned
tables; a model could be dropped in as another policy.
"""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from atlas.agentic.tools import Registered
from atlas.llm.prompting import parse_call


@dataclass
class Step:
    tool: str
    arguments: dict[str, Any]
    observation: str
    seconds: float
    ok: bool


@dataclass
class State:
    goal: str
    history: list[Step] = field(default_factory=list)  # the message history
    notes: dict[str, str] = field(default_factory=dict)  # short-term memory for this run
    plan: list[str] = field(default_factory=list)  # to-do list
    answer: str | None = None

    def save(self, path: Path) -> None:
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(asdict(self)))
        pending.replace(path)

    @classmethod
    def load(cls, path: Path) -> "State":
        data = json.loads(path.read_text())
        data["history"] = [Step(**s) for s in data["history"]]
        return cls(**data)


# A policy returns a JSON tool call, or {"answer": text} to stop.
Policy = Callable[[State], str]


class Breaker:
    """Circuit breaker: after `limit` failures in a row a tool is left alone."""

    def __init__(self, limit: int = 3) -> None:
        self.limit = limit
        self.failures: dict[str, int] = {}

    def open(self, name: str) -> bool:
        return self.failures.get(name, 0) >= self.limit

    def record(self, name: str, ok: bool) -> None:
        self.failures[name] = 0 if ok else self.failures.get(name, 0) + 1


def run(state: State, policy: Policy, tools: list[Registered], *, max_steps: int = 6,
        retries: int = 1, approve: Callable[[str, dict[str, Any]], bool] = lambda n, a: False,
        checkpoint: Path | None = None, breaker: Breaker | None = None) -> State:  # fmt: skip
    by_name = {t.spec.name: t for t in tools}
    breaker = breaker or Breaker()
    while state.answer is None and len(state.history) < max_steps:
        decision = policy(state)
        try:
            parsed = json.loads(decision)
            if "answer" in parsed:
                state.answer = str(parsed["answer"])
                break
            name, arguments = parse_call(decision, [t.spec for t in tools])
        except (ValueError, TypeError) as error:
            state.history.append(Step("invalid", {}, str(error), 0.0, False))
            continue
        tool = by_name[name]
        start = time.perf_counter()
        if breaker.open(name):
            ok, seen = False, "this tool keeps failing and is switched off"
        elif tool.needs_approval and not approve(name, arguments):
            ok, seen = False, "a person did not approve this"
        else:
            ok, seen = False, ""
            for _ in range(retries + 1):
                try:
                    ok, seen = True, str(tool.run(**arguments))
                    break
                except (ValueError, OSError, TimeoutError) as error:
                    seen = f"error: {error}"
            breaker.record(name, ok)
        state.history.append(Step(name, arguments, seen, time.perf_counter() - start, ok))
        if checkpoint:
            state.save(checkpoint)
    if state.answer is None:
        state.answer = "I stopped at the step limit without finishing."
    if checkpoint:
        state.save(checkpoint)
    return state


def trace_summary(states: list[State]) -> dict[str, float]:
    steps = [s for state in states for s in state.history]
    return {
        "runs": len(states),
        "steps_per_run": len(steps) / max(1, len(states)),
        "failed_step_share": sum(not s.ok for s in steps) / max(1, len(steps)),
        "seconds_per_run": sum(s.seconds for s in steps) / max(1, len(states)),
    }


def planner(steps: list[tuple[str, dict[str, Any]]]) -> Policy:
    """Plan first (a to-do list), then work through it, then answer with the last result."""

    def policy(state: State) -> str:
        if not state.plan and not state.history:
            state.plan = [json.dumps({"name": n, "arguments": a}) for n, a in steps]
        if state.plan:
            return state.plan.pop(0)
        return json.dumps({"answer": state.history[-1].observation if state.history else ""})

    return policy
