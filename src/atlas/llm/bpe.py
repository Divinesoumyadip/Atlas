"""Byte-pair encoding from scratch.

Digits are never merged, so the model always sees a number digit by digit. A token may end
a line but never continues past it: otherwise a prompt ending in a newline is tokenised
differently from the same text inside a training document.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

END = "<end>"


def _merge(ids: list[int], pair: tuple[int, int], new: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


@dataclass(frozen=True)
class Tokenizer:
    """Id 0 ends a document. Ids 1.. are characters, then merges in the order learned."""

    pieces: tuple[str, ...]
    merges: tuple[tuple[int, int], ...]

    @property
    def size(self) -> int:
        return len(self.pieces)

    @classmethod
    def train(cls, documents: list[str], merges: int) -> "Tokenizer":
        if not documents or merges < 0:
            raise ValueError("need documents and a non-negative number of merges")
        pieces = [END, *sorted({c for d in documents for c in d})]
        index = {p: i for i, p in enumerate(pieces)}
        corpus = Counter(documents)
        encoded = [([index[c] for c in d], n) for d, n in corpus.items()]
        learned: list[tuple[int, int]] = []
        for _ in range(merges):
            pairs: Counter[tuple[int, int]] = Counter()
            for ids, n in encoded:
                for pair in pairwise(ids):
                    pairs[pair] += n
            allowed = [
                (count, pair)
                for pair, count in pairs.items()
                if count > 1
                and not pieces[pair[0]].endswith("\n")
                and not any(ch.isdigit() for i in pair for ch in pieces[i])
            ]
            if not allowed:
                break
            _, best = max(allowed)
            new = len(pieces)
            pieces.append(pieces[best[0]] + pieces[best[1]])
            learned.append(best)
            encoded = [(_merge(ids, best, new), n) for ids, n in encoded]
        return cls(tuple(pieces), tuple(learned))

    def encode(self, text: str) -> list[int]:
        index = {p: i for i, p in enumerate(self.pieces[: self.size - len(self.merges)])}
        if unknown := set(text) - set(index):
            raise ValueError(f"characters not in the vocabulary: {sorted(unknown)}")
        ids = [index[c] for c in text]
        first_new = self.size - len(self.merges)
        for offset, pair in enumerate(self.merges):
            ids = _merge(ids, pair, first_new + offset)
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self.pieces[i] for i in ids if i != 0)
