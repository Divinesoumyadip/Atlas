"""Write a measured run with its config, versions and code revision."""

import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def record(name: str, config: dict[str, Any], metrics: dict[str, Any]) -> None:
    revision = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    report = {
        "config": config,
        "code_revision": revision,
        "versions": {"python": platform.python_version()}
        | {p: version(p) for p in ("numpy", "scikit-learn", "torch")},
        "metrics": metrics,
    }
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
