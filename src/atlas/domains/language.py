"""Language tasks on algebra text: embeddings, sequences, tagging, translation and scoring."""

import math
import re
from collections import Counter

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

WORD = re.compile(r"[a-z]+")


def embeddings(
    sentences: list[str], size: int = 16, window: int = 3
) -> dict[str, NDArray[np.float64]]:
    """Word vectors from co-occurrence: positive pointwise mutual information, then SVD."""
    tokens = [WORD.findall(s.lower()) for s in sentences]
    words = sorted({w for t in tokens for w in t})
    index = {w: i for i, w in enumerate(words)}
    counts = np.zeros((len(words), len(words)))
    for t in tokens:
        for i, w in enumerate(t):
            for other in t[max(0, i - window) : i] + t[i + 1 : i + window + 1]:
                counts[index[w], index[other]] += 1
    total = counts.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(counts * total / np.outer(counts.sum(1), counts.sum(0)))
    u, s, _ = np.linalg.svd(np.nan_to_num(np.maximum(pmi, 0), posinf=0))
    vectors = u[:, :size] * np.sqrt(s[:size])
    return {w: vectors[i] for w, i in index.items()}


ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def phrases(n: int, seed: int) -> list[tuple[str, str]]:
    """English sentences paired with the equation they describe."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a, b, c = int(rng.integers(2, 10)), int(rng.integers(1, 10)), int(rng.integers(0, 10))
        plus = bool(rng.integers(2))
        op, sign = ("plus", "+") if plus else ("minus", "-")
        english = f"{ONES[a]} times a number {op} {ONES[b]} is {ONES[c]}"
        out.append((english, f"{a}x{sign}{b}={c}"))
    return out


class Seq2Seq(nn.Module):
    """A GRU reads the words; a second GRU writes the equation one character at a time."""

    def __init__(self, words: int, chars: int, width: int = 64) -> None:
        super().__init__()
        self.read = nn.Embedding(words, width)
        self.encode = nn.GRU(width, width, batch_first=True)
        self.write = nn.Embedding(chars, width)
        self.decode = nn.GRU(width, width, batch_first=True)
        self.out = nn.Linear(width, chars)

    def forward(self, source: Tensor, target: Tensor) -> Tensor:
        _, state = self.encode(self.read(source))
        hidden, _ = self.decode(self.write(target), state)
        scores: Tensor = self.out(hidden)
        return scores


CHARS = "^$0123456789x+-="


def translate_experiment(train: int, test: int, epochs: int, seed: int = 0) -> float:
    """Share of unseen sentences turned into exactly the right equation."""
    torch.manual_seed(seed)
    data = phrases(train, seed)
    words = sorted({w for s, _ in phrases(2000, 99) for w in s.split()})
    ids = {w: i for i, w in enumerate(words)}

    def encode(pairs: list[tuple[str, str]]) -> tuple[Tensor, Tensor]:
        source = torch.tensor([[ids[w] for w in s.split()] for s, _ in pairs])
        target = torch.tensor([[CHARS.index(c) for c in f"^{e}$"] for _, e in pairs])
        return source, target

    x, y = encode(data)
    model = Seq2Seq(len(words), len(CHARS))
    opt = torch.optim.Adam(model.parameters(), 5e-3)
    for _ in range(epochs):
        for rows in torch.randperm(len(x)).split(64):
            scores = model(x[rows], y[rows, :-1])
            opt.zero_grad()
            nn.functional.cross_entropy(scores.flatten(0, 1), y[rows, 1:].flatten()).backward()
            opt.step()
    seen = {s for s, _ in data}
    fresh = [p for p in phrases(test * 3, seed + 1) if p[0] not in seen][:test]
    x, y = encode(fresh)
    out = y[:, :1]
    with torch.no_grad():
        for _ in range(y.shape[1] - 1):
            out = torch.cat([out, model(x, out)[:, -1:].argmax(-1)], dim=1)
    return float((out == y).all(1).float().mean())


class MaskedEncoder(nn.Module):
    """BERT in miniature: hide a character and predict it from both sides."""

    def __init__(self, length: int, vocab: int = len(CHARS) + 1, width: int = 48) -> None:
        super().__init__()
        self.tokens = nn.Embedding(vocab, width)
        self.places = nn.Parameter(torch.zeros(length, width))
        layer = nn.TransformerEncoderLayer(width, 4, width * 2, 0.0, batch_first=True)
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(width, vocab)

    def forward(self, x: Tensor) -> Tensor:
        scores: Tensor = self.out(self.body(self.tokens(x) + self.places))
        return scores


def mask_experiment(steps: int, seed: int = 0) -> float:
    """Accuracy at restoring a hidden '=' , 'x' or sign in unseen equations."""
    torch.manual_seed(seed)
    mask = len(CHARS)
    text = [e for _, e in phrases(3000, seed)]
    x = torch.tensor([[CHARS.index(c) for c in e] for e in text])
    model = MaskedEncoder(x.shape[1])
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    symbols = torch.tensor([CHARS.index(c) for c in "x+-="])

    def hide(batch: Tensor) -> tuple[Tensor, Tensor]:
        # hide one symbol position per row (positions 1, 2 and 4)
        where = torch.tensor([1, 2, 4])[torch.randint(3, (len(batch),))]
        masked = batch.clone()
        masked[torch.arange(len(batch)), where] = mask
        return masked, where

    for _ in range(steps):
        batch = x[torch.randint(2000, (64,))]
        masked, where = hide(batch)
        rows = torch.arange(len(batch))
        loss = nn.functional.cross_entropy(model(masked)[rows, where], batch[rows, where])
        opt.zero_grad()
        loss.backward()
        opt.step()
    batch = x[2000:]
    masked, where = hide(batch)
    rows = torch.arange(len(batch))
    with torch.no_grad():
        guess = model(masked)[rows, where][:, symbols].argmax(1)
    return float((symbols[guess] == batch[rows, where]).float().mean())


ENTITY = re.compile(
    r"(?P<NUMBER>\d+(\.\d+)?)|(?P<VARIABLE>(?<![a-z])[xyz](?![a-z]))|"
    r"(?P<OPERATOR>[+\-*/=<>]|\b(?:plus|minus|times|equals)\b)"
)


def entities(text: str) -> list[tuple[str, str]]:
    """Rule-based tagging of the maths in a sentence."""
    return [(m.lastgroup or "", m.group()) for m in ENTITY.finditer(text.lower())]


def summarise(sentences: list[str], k: int) -> list[str]:
    """TextRank: keep the sentences most similar to the others, in their original order."""
    if not 1 <= k <= len(sentences):
        raise ValueError("k must be between 1 and the number of sentences")
    bags = [set(WORD.findall(s.lower())) for s in sentences]
    link = np.array(
        [
            [
                len(a & b) / (1 + math.log(1 + len(a) * len(b))) if i != j else 0.0
                for j, b in enumerate(bags)
            ]
            for i, a in enumerate(bags)
        ]
    )
    link /= np.maximum(link.sum(0), 1e-9)
    rank = np.full(len(sentences), 1 / len(sentences))
    for _ in range(50):
        rank = 0.15 / len(sentences) + 0.85 * link @ rank
    return [sentences[i] for i in sorted(np.argsort(-rank, kind="stable")[:k])]


def bleu(candidate: str, reference: str, order: int = 4) -> float:
    a, b = candidate.lower().split(), reference.lower().split()
    if len(a) < order or len(b) < order:
        return float(a == b)
    precisions = []
    for n in range(1, order + 1):
        got = Counter(tuple(a[i : i + n]) for i in range(len(a) - n + 1))
        true = Counter(tuple(b[i : i + n]) for i in range(len(b) - n + 1))
        precisions.append(sum((got & true).values()) / sum(got.values()))
    if min(precisions) == 0:
        return 0.0
    brevity = min(1.0, math.exp(1 - len(b) / len(a)))
    return brevity * math.exp(sum(map(math.log, precisions)) / order)


def rouge_l(candidate: str, reference: str) -> float:
    """F1 of the longest common subsequence of words."""
    a, b = candidate.lower().split(), reference.lower().split()
    row = [0] * (len(b) + 1)
    for word in a:
        previous = 0
        for j, other in enumerate(b, start=1):
            previous, row[j] = row[j], previous + 1 if word == other else max(row[j], row[j - 1])
    if not row[-1]:
        return 0.0
    precision, recall = row[-1] / len(a), row[-1] / len(b)
    return 2 * precision * recall / (precision + recall)


class Dialogue:
    """A hint conversation with memory: nudge, then method, then the next step, never first."""

    HINTS = (
        "What is being done to x? Undo the adding or taking away first.",
        "Do the same to both sides, one operation on each line.",
        "Send me your next line and I will mark it.",
    )

    def __init__(self) -> None:
        self.turn = 0

    def reply(self, message: str) -> str:
        if re.search(r"\b(answer|solve it)\b", message.lower()):
            return "I will not give the answer, but I will check yours."
        hint = self.HINTS[min(self.turn, len(self.HINTS) - 1)]
        self.turn += 1
        return hint
