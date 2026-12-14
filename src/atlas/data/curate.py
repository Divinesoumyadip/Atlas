"""Curating training text: near-duplicate removal (MinHash) and train/test contamination."""

import zlib
from collections import defaultdict

import numpy as np

_PRIME = (1 << 31) - 1


def shingles(text: str, size: int = 4) -> set[int]:
    text = " ".join(text.lower().split())
    return {zlib.crc32(text[i : i + size].encode()) for i in range(max(1, len(text) - size + 1))}


def signature(text: str, hashes: int = 64) -> tuple[int, ...]:
    rng = np.random.default_rng(0)
    a = rng.integers(1, _PRIME, hashes, dtype=np.int64)
    b = rng.integers(0, _PRIME, hashes, dtype=np.int64)
    values = np.array(sorted(shingles(text)), dtype=np.int64) % _PRIME
    return tuple(((values[:, None] * a + b) % _PRIME).min(axis=0).tolist())


def deduplicate(texts: list[str], threshold: float = 0.8, band: int = 4) -> list[int]:
    """Indices to keep. Candidates share a band; each is then checked by exact Jaccard."""
    buckets: defaultdict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    sets = [shingles(t) for t in texts]
    keep: list[int] = []
    for i, text in enumerate(texts):
        sig = signature(text)
        keys = [(j, sig[j : j + band]) for j in range(0, len(sig), band)]
        near = {k for key in keys for k in buckets[key]}
        if any(len(sets[i] & sets[k]) / len(sets[i] | sets[k]) >= threshold for k in near):
            continue
        keep.append(i)
        for key in keys:
            buckets[key].append(i)
    return keep


def contaminated(train: list[str], test: list[str]) -> list[int]:
    """Test items whose text, ignoring space and case, also appears in training."""
    seen = {"".join(t.lower().split()) for t in train}
    return [i for i, t in enumerate(test) if "".join(t.lower().split()) in seen]
