"""Router, chain, parallel workers, evaluator loop, orchestrator, debate and streaming."""

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")


def route(message: str, routes: dict[str, Callable[[str], bool]], default: str) -> str:
    return next((name for name, matches in routes.items() if matches(message)), default)


def chain[T](value: T, steps: Sequence[Callable[[T], T]]) -> T:
    for step in steps:
        value = step(value)
    return value


def parallel[T](work: Callable[[str], T], items: list[str], workers: int = 4) -> list[T]:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(work, items))


def evaluator_loop(propose: Callable[[int], str], accept: Callable[[str], bool],
                   tries: int = 5) -> tuple[str, int]:  # fmt: skip
    """Generate until a checker accepts. Returns the last proposal and how many were made."""
    if tries < 1:
        raise ValueError("need at least one try")
    for attempt in range(tries):
        out = propose(attempt)
        if accept(out):
            break
    return out, attempt + 1


def orchestrate(task: str, split: Callable[[str], list[str]], worker: Callable[[str], str],
                join: Callable[[list[str]], str]) -> str:  # fmt: skip
    """A lead agent splits the job, sub-agents do the parts, the lead puts them together."""
    return join(parallel(worker, split(task)))


def debate(proposers: list[Callable[[str], str]], judge: Callable[[str, str], float],
           question: str) -> str:  # fmt: skip
    """Several agents answer; the one the judge scores highest wins."""
    if not proposers:
        raise ValueError("need at least one proposer")
    return max((p(question) for p in proposers), key=lambda a: judge(question, a))


def stream(text: str) -> Iterator[str]:
    """Server-sent events, one word at a time, then a done marker."""
    for word in text.split():
        yield f"data: {word}\n\n"
    yield "event: done\ndata: \n\n"
