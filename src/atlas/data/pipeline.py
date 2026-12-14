"""PDF folder to checked, versioned passages. Fails closed: any quality issue stops it."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from atlas.data.chunk import Chunk, chunk_sections, data_version
from atlas.data.extract import extract
from atlas.data.quality import Issue, check


class QualityError(Exception):
    def __init__(self, issues: list[Issue]) -> None:
        super().__init__("\n".join(f"{i.check} in {i.chunk_id}: {i.detail}" for i in issues))
        self.issues = issues


@dataclass(frozen=True)
class Build:
    version: str
    chunks: list[Chunk]
    sources: dict[str, str]  # file name to SHA-256


def build(pdf_dir: Path) -> Build:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise ValueError(f"no PDF files in {pdf_dir}")
    chunks = [c for p in pdfs for c in chunk_sections(p.stem, extract(p))]
    if issues := check(chunks):
        raise QualityError(issues)
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in pdfs}
    return Build(data_version(chunks), chunks, sources)


def write(result: Build, out: Path) -> Path:
    """Save passages and a manifest under out/<version>/."""
    folder = out / result.version
    folder.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(asdict(c)) for c in result.chunks)
    (folder / "chunks.jsonl").write_text("\n".join(lines) + "\n")
    manifest = {"version": result.version, "sources": result.sources, "chunks": len(result.chunks)}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return folder
