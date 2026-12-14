"""Hybrid search in memory: BM25 and LSA, merged, then reranked."""

import math
from collections import Counter

from atlas.data.chunk import Chunk
from atlas.data.embed import Lsa, tokens

STOP = frozenset(
    """a an the is are am was be do does did i my me we you it of to in on for and or with what
    how why when which who can could should would that this these those if so as at by from not
    no get got tell one""".split()  # noqa: SIM905
)


def content_words(text: str) -> list[str]:
    """Words that carry meaning, with a crude plural strip."""
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in tokens(text) if t not in STOP]


class Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        if len(chunks) < 2:
            raise ValueError("need at least two passages")
        self.chunks = chunks
        texts = [f"{c.section_title} {c.text}" for c in chunks]
        self.counts = [Counter(content_words(t)) for t in texts]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.mean_length = sum(self.lengths) / len(chunks)
        frequency = Counter(w for c in self.counts for w in c)
        self.idf = {
            w: math.log(1 + (len(chunks) - n + 0.5) / (n + 0.5)) for w, n in frequency.items()
        }
        self.unknown_idf = math.log(1 + 2 * len(chunks))
        self.lsa = Lsa.fit(texts)
        self.vectors = [self.lsa.embed(t) for t in texts]

    def bm25(self, query: str) -> list[float]:
        words = set(content_words(query))
        out = []
        for counts, length in zip(self.counts, self.lengths, strict=True):
            norm = 1.2 * (0.25 + 0.75 * length / self.mean_length)
            out.append(
                sum(self.idf[w] * counts[w] * 2.2 / (counts[w] + norm) for w in words if counts[w])
            )
        return out

    def dense(self, query: str) -> list[float]:
        q = self.lsa.embed(query)
        return [0.0 if q is None or v is None else float(q @ v) for v in self.vectors]

    def search(self, query: str, k: int = 3, method: str = "hybrid") -> list[int]:
        """Indexes of the best passages. method: bm25, lsa, hybrid or rerank."""
        if method not in ("bm25", "lsa", "hybrid", "rerank"):
            raise ValueError(f"unknown method {method}")

        def order(scores: list[float]) -> list[int]:
            return sorted(range(len(scores)), key=lambda i: (-scores[i], i))

        sparse, dense = self.bm25(query), self.dense(query)
        if method == "bm25":
            return order(sparse)[:k]
        if method == "lsa":
            return order(dense)[:k]
        fused = [0.0] * len(self.chunks)
        for ranking in (order(sparse), order(dense)):
            for rank, i in enumerate(ranking):
                fused[i] += 1 / (60 + rank)  # reciprocal rank fusion
        top = order(fused)[: max(k, 8)]
        if method == "hybrid":
            return top[:k]
        words = set(content_words(query))
        best = max(sparse) or 1.0

        def rerank(i: int) -> float:
            title = set(content_words(self.chunks[i].section_title))
            return sparse[i] / best + 0.3 * max(dense[i], 0) + 0.3 * len(words & title)

        return sorted(top, key=lambda i: (-rerank(i), i))[:k]

    def coverage(self, query: str, i: int) -> float:
        """Share of the question's meaning-bearing words (by rarity) found in passage i."""
        words = set(content_words(query))
        total = sum(self.idf.get(w, self.unknown_idf) for w in words)
        return sum(self.idf[w] for w in words if self.counts[i][w]) / total if total else 0.0
