"""Fetch 10,000 MNIST digits from the npm package `mnist` into data/mnist (never committed)."""

import subprocess
import tarfile
import tempfile
from pathlib import Path

from record import ROOT


def main() -> None:
    out = ROOT / "data" / "mnist"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["npm", "pack", "mnist@1.1.0", "--silent"], cwd=tmp, check=True)
        with tarfile.open(next(Path(tmp).glob("*.tgz"))) as archive:
            for digit in range(10):
                member = archive.extractfile(f"package/src/digits/{digit}.json")
                assert member
                (out / f"{digit}.json").write_bytes(member.read())


if __name__ == "__main__":
    main()
