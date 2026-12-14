"""Tools with schemas, read from the API's own documentation, and a sandbox for sums."""

import ast
import resource
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from atlas.llm.prompting import Tool


@dataclass(frozen=True)
class Registered:
    spec: Tool
    description: str  # what the model or router reads when choosing
    run: Callable[..., Any]
    needs_approval: bool = False


def tools_from_openapi(document: dict[str, Any]) -> list[dict[str, str]]:
    """Read an API's docs and list what can be called."""
    return [
        {"method": method.upper(), "path": path, "summary": op.get("summary", "")}
        for path, operations in document.get("paths", {}).items()
        for method, op in operations.items()
    ]


def describe(tools: list[Registered]) -> str:
    """The instruction block a language model would get: one line per tool."""
    return "\n".join(
        f"- {t.spec.name}({', '.join(t.spec.parameters)}): {t.description}" for t in tools
    )


_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult,
            ast.Div, ast.USub, ast.UAdd)  # fmt: skip


def _limit() -> None:  # pragma: no cover - runs in the child process
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2,) * 2)


def sandbox(expression: str) -> float:
    """Evaluate arithmetic in a separate, limited Python. Only numbers and + - * / pass."""
    if len(expression) > 200:
        raise ValueError("expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError("not arithmetic") from error
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED) or (
            isinstance(node, ast.Constant) and type(node.value) not in (int, float)
        ):
            raise ValueError("only numbers with + - * / and brackets are allowed")
    done = subprocess.run(
        [sys.executable, "-I", "-c", "import sys; print(eval(sys.argv[1], {'__builtins__': {}}))",
         expression], capture_output=True, text=True, timeout=5, preexec_fn=_limit,
    )  # fmt: skip
    if done.returncode:
        raise ValueError("could not evaluate that")
    return float(done.stdout)
