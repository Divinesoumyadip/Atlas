"""Tick checklist items. Each needs code, a test and a result file that all exist.

usage: tick.py batch.json  ({"done": {item: [code, test, result]}, "not_applicable": {item: why}})
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def apply(status: dict[str, dict[str, str]], batch: dict[str, dict[str, object]]) -> None:
    for item, paths in batch.get("done", {}).items():
        assert isinstance(paths, list)
        if len(paths) != 3 or not all((ROOT / p).exists() for p in paths):
            raise ValueError(f"{item}: needs existing code, test and result files, got {paths}")
        status["done"][item] = ", ".join(paths)
        status["planned"].pop(item, None)
    for item, why in batch.get("not_applicable", {}).items():
        status["not_applicable"][item] = str(why)
        status["planned"].pop(item, None)


def main() -> None:
    path = ROOT / "scripts" / "skills_status.json"
    status = json.loads(path.read_text())
    apply(status, json.loads(Path(sys.argv[1]).read_text()))
    path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
