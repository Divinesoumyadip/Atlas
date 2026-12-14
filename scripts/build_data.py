"""Build the passages the app serves into data/current/chunks.jsonl."""

import shutil
import tempfile
from pathlib import Path

from atlas.data.pipeline import build, write
from record import ROOT
from render_books import render_all


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        render_all(Path(tmp))
        folder = write(build(Path(tmp)), ROOT / "data" / "versions")
    current = ROOT / "data" / "current"
    shutil.rmtree(current, ignore_errors=True)
    shutil.copytree(folder, current)
    print(current / "chunks.jsonl")


if __name__ == "__main__":
    main()
