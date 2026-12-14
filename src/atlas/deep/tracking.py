"""Experiment tracking: every run in results/ as one table, and what changed between two."""

import json
from pathlib import Path
from typing import Any


def flatten(value: Any, prefix: str = "") -> dict[str, float]:
    if isinstance(value, dict):
        out: dict[str, float] = {}
        for key, item in value.items():
            out |= flatten(item, f"{prefix}{key}.")
        return out
    if isinstance(value, int | float) and not isinstance(value, bool):
        return {prefix[:-1]: float(value)}
    return {}


def runs(folder: Path) -> dict[str, dict[str, Any]]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}


def compare(
    old: dict[str, Any], new: dict[str, Any], tolerance: float = 1e-9
) -> dict[str, tuple[float, float]]:
    """Metrics present in both runs that moved by more than the tolerance."""
    a, b = flatten(old["metrics"]), flatten(new["metrics"])
    return {k: (a[k], b[k]) for k in a.keys() & b.keys() if abs(a[k] - b[k]) > tolerance}


def missing_provenance(run: dict[str, Any]) -> list[str]:
    return [k for k in ("config", "code_revision", "versions", "metrics") if k not in run]
