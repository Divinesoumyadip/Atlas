"""Ways to generate: forced JSON, speculative decoding, and search with a checker."""

import json

import torch

from atlas.llm.bpe import Tokenizer
from atlas.llm.model import GPT, next_token


@torch.no_grad()
def answer_json(model: GPT, tokenizer: Tokenizer, question: str, digits: int = 3) -> str:
    """Force the reply to be {"x": <integer>}: only the number is chosen by the model."""
    ids = tokenizer.encode(question + "x=")
    minus = tokenizer.encode("-")
    numbers = [tokenizer.encode(str(d)) for d in range(10)]
    end = tokenizer.encode("\n")
    single = [t[0] for t in (*numbers, minus, end) if len(t) == 1]
    chosen: list[int] = []
    for position in range(digits + 1):
        if len(ids) >= model.config.context:
            break
        logits = model(torch.tensor([ids]))[0, -1]
        allowed = [t for t in single
                   if not (t in minus and position > 0)
                   and not (t in end and not any(c != minus[0] for c in chosen))]  # fmt: skip
        best = max(allowed, key=lambda t: float(logits[t]))
        if best in end:
            break
        chosen.append(best)
        ids.append(best)
    text = tokenizer.decode(chosen)
    value = int(text) if text.lstrip("-").isdigit() else 0
    return json.dumps({"x": value})


@torch.no_grad()
def speculative(target: GPT, draft: GPT, ids: list[int], max_new: int,
                ahead: int = 4) -> tuple[list[int], int]:  # fmt: skip
    """Greedy decoding where a small model guesses `ahead` tokens and the big one checks them.

    Returns the same tokens the big model alone would give, and the number of its calls.
    """
    ids, start, calls = list(ids), len(ids), 0
    limit = min(start + max_new, target.config.context)
    while len(ids) < limit:
        guess = list(ids)
        for _ in range(min(ahead, limit - len(ids))):
            guess.append(int(draft(torch.tensor([guess]))[0, -1].argmax()))
        checked = target(torch.tensor([guess]))[0].argmax(-1)
        calls += 1
        for i in range(len(ids), len(guess) + 1):
            if i >= limit:
                break
            true = int(checked[i - 1])
            if true == 0:
                return ids[start:], calls
            ids.append(true)
            if i >= len(guess) or guess[i] != true:
                break
    return ids[start:], calls


@torch.no_grad()
def sample_many(model: GPT, tokenizer: Tokenizer, question: str, k: int, temperature: float,
                seed: int) -> list[str]:  # fmt: skip
    """k sampled solutions, for a checker to choose between."""
    generator = torch.Generator().manual_seed(seed)
    start = tokenizer.encode(question)
    rows = torch.tensor([start] * k)
    done = torch.zeros(k, dtype=torch.bool)
    while rows.shape[1] < model.config.context and not done.all():
        token = next_token(model(rows)[:, -1], temperature, generator=generator)
        token = torch.where(done, torch.zeros_like(token), token)
        done |= token == 0
        rows = torch.cat([rows, token[:, None]], 1)
    out = []
    for row in rows[:, len(start) :].tolist():
        out.append(tokenizer.decode(row[: row.index(0)] if 0 in row else row))
    return out
