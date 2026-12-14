"""A coding agent in miniature: fix a one-operator bug by editing and running the tests.

It searches edits rather than writing code, so it only repairs the kind of bug it can express.
"""

import ast
import copy
from collections.abc import Iterator

SOURCE = """
def solve(a, b, c, d):
    k = a - c
    r = d - b
    return r // k

def price(items, rate):
    total = 0
    for x in items:
        total = total + x * rate
    return total

def clamp(x, low, high):
    if x < low:
        return low
    if x > high:
        return high
    return x
"""
SWAPS: list[tuple[type, ...]] = [(ast.Add, ast.Sub, ast.Mult, ast.FloorDiv),
                                 (ast.Lt, ast.LtE, ast.Gt, ast.GtE)]  # fmt: skip


def mutants(source: str) -> Iterator[str]:
    """Every program one operator away."""
    tree = ast.parse(source)
    spots = [n for n in ast.walk(tree) if isinstance(n, ast.BinOp | ast.Compare)]
    for index, node in enumerate(spots):
        current = node.op if isinstance(node, ast.BinOp) else node.ops[0]
        for group in SWAPS:
            for other in group if type(current) in group else ():
                if other is type(current):
                    continue
                edited = copy.deepcopy(tree)
                target = [n for n in ast.walk(edited) if isinstance(n, ast.BinOp | ast.Compare)][
                    index
                ]
                if isinstance(target, ast.BinOp):
                    target.op = other()
                else:
                    assert isinstance(target, ast.Compare)
                    target.ops[0] = other()
                yield ast.unparse(edited)


TESTS: list[tuple[str, tuple[object, ...], object]] = [
    ("solve", (3, 2, 1, 10), 4), ("solve", (5, -7, 2, 8), 5), ("price", ([1, 2, 3], 2), 12),
    ("clamp", (5, 0, 3), 3), ("clamp", (-2, 0, 3), 0), ("clamp", (2, 0, 3), 2),
]  # fmt: skip


def passes(source: str) -> bool:
    """Run the tests. Only our own fixed program and its mutants are ever executed here."""
    scope: dict[str, object] = {}
    try:
        exec(compile(source, "<program>", "exec"), {"__builtins__": {}}, scope)
        return all(scope[name](*args) == want for name, args, want in TESTS)  # type: ignore[operator]
    except (ZeroDivisionError, TypeError, NameError):
        return False


def repair(buggy: str, budget: int = 200) -> tuple[str | None, int]:
    for tried, candidate in enumerate(mutants(buggy), start=1):
        if tried > budget:
            break
        if passes(candidate):
            return candidate, tried
    return None, min(budget, sum(1 for _ in mutants(buggy)))


def benchmark() -> dict[str, float]:
    """Inject every single-operator bug that the tests notice, then try to repair each."""
    bugs = [m for m in mutants(SOURCE) if not passes(m)]
    results = [repair(b) for b in bugs]
    return {
        "bugs": len(bugs),
        "fixed_share": sum(fix is not None for fix, _ in results) / len(bugs),
        "mean_edits_tried": sum(n for _, n in results) / len(bugs),
    }
