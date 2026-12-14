"""Latent semantic analysis: TF-IDF reduced with our own SVD.

A stand-in that needs no downloaded model. It only links words that occur in this corpus,
so P6 replaces it with a neural embedding model.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from atlas.maths.linalg import Array, svd

TOKEN = re.compile(r"[a-z]+|\d+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


@dataclass(frozen=True)
class Lsa:
    vocabulary: dict[str, int]
    idf: Array
    basis: Array  # terms x dimensions

    @property
    def dimensions(self) -> int:
        return int(self.basis.shape[1])

    def _weights(self, text: str) -> Array:
        row = np.zeros(len(self.vocabulary))
        for term, count in Counter(tokens(text)).items():
            if term in self.vocabulary:
                row[self.vocabulary[term]] = (1 + math.log(count)) * self.idf[self.vocabulary[term]]
        norm = np.linalg.norm(row)
        return row / norm if norm else row

    def embed(self, text: str) -> Array | None:
        """Unit vector, or None when no word of the text is known."""
        vector = self.basis.T @ self._weights(text)
        norm = np.linalg.norm(vector)
        return np.asarray(vector / norm, dtype=np.float64) if norm > 1e-12 else None

    @classmethod
    def fit(cls, documents: list[str], dimensions: int = 32) -> "Lsa":
        if len(documents) < 2 or dimensions < 1:
            raise ValueError("need at least 2 documents and 1 dimension")
        frequency = Counter(t for d in documents for t in set(tokens(d)))
        vocabulary = {term: i for i, term in enumerate(sorted(frequency))}
        idf = np.array(
            [math.log((1 + len(documents)) / (1 + frequency[t])) + 1 for t in vocabulary]
        )
        blank = cls(vocabulary, idf, np.zeros((len(vocabulary), 0)))
        matrix = np.column_stack([blank._weights(d) for d in documents])
        u, s, _ = svd(matrix)
        return cls(vocabulary, idf, u[:, : min(dimensions, int((s > 0).sum()))])
