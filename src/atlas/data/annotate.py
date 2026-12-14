"""Labelling: a queue that gives each item to two raters and measures how far they agree."""

from collections import Counter


def kappa(first: list[str], second: list[str]) -> float:
    """Cohen's kappa: agreement beyond what the raters' label frequencies would give by chance."""
    if len(first) != len(second) or not first:
        raise ValueError("need two label lists of the same non-zero length")
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    a, b = Counter(first), Counter(second)
    chance = sum(a[label] * b[label] for label in a) / n**2
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)


class Queue:
    def __init__(self, items: list[str], raters: int = 2) -> None:
        self.items, self.raters = items, raters
        self.labels: list[dict[str, str]] = [{} for _ in items]

    def next_for(self, rater: str) -> int | None:
        for i, got in enumerate(self.labels):
            if rater not in got and len(got) < self.raters:
                return i
        return None

    def submit(self, rater: str, item: int, label: str) -> None:
        if rater in self.labels[item] or len(self.labels[item]) >= self.raters:
            raise ValueError("this item is not waiting for that rater")
        self.labels[item][rater] = label

    def disagreements(self) -> list[int]:
        return [i for i, got in enumerate(self.labels) if len(set(got.values())) > 1]
