"""A file-based model registry: versions by content hash, promotion and rollback."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


class Registry:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.index = root / "index.json"

    def _read(self) -> dict[str, Any]:
        if not self.index.is_file():
            return {"versions": {}, "production": []}
        data: dict[str, Any] = json.loads(self.index.read_text())
        return data

    def _write(self, data: dict[str, Any]) -> None:
        temporary = self.index.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(self.index)  # atomic: never a half-written index

    def add(self, file: Path, metrics: dict[str, float]) -> str:
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        version = digest[:12]
        shutil.copyfile(file, self.root / version)
        data = self._read()
        data["versions"][version] = {"sha256": digest, "metrics": metrics}
        self._write(data)
        return version

    def path(self, version: str) -> Path:
        """The stored file, only if it still matches its recorded hash."""
        entry = self._read()["versions"][version]
        file = self.root / version
        if hashlib.sha256(file.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"model {version} has been changed on disk")
        return file

    def production(self) -> str | None:
        history = self._read()["production"]
        return history[-1] if history else None

    def promote(self, version: str, metric: str, tolerance: float = 0.0) -> None:
        """Make a version live, unless it scores worse than the live one (higher is better)."""
        data = self._read()
        score = data["versions"][version]["metrics"][metric]
        live = self.production()
        if live and score < data["versions"][live]["metrics"][metric] - tolerance:
            raise ValueError(f"{version} is worse than {live} on {metric}; not promoted")
        data["production"].append(version)
        self._write(data)

    def rollback(self) -> str:
        data = self._read()
        if len(data["production"]) < 2:
            raise ValueError("there is no earlier version to go back to")
        data["production"].pop()
        self._write(data)
        return str(data["production"][-1])
