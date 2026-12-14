"""Training loop and evaluation. Every random choice comes from the seed."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from atlas.data.quality import parse_linear
from atlas.llm.bpe import Tokenizer
from atlas.llm.data import Problem, prompt, solution
from atlas.llm.model import GPT, Config, next_token

IGNORE = -100


@dataclass(frozen=True)
class Settings:
    steps: int = 4000
    batch: int = 64
    lr: float = 3e-3
    warmup: int = 200
    weight_decay: float = 0.05
    clip: float = 1.0


def learning_rate(step: int, s: Settings) -> float:
    """Linear warmup, then cosine decay to zero."""
    if step < s.warmup:
        return s.lr * (step + 1) / s.warmup
    progress = (step - s.warmup) / max(1, s.steps - s.warmup)
    return s.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def encode_documents(tokenizer: Tokenizer, texts: list[str], context: int) -> torch.Tensor:
    """One document per row, ended by id 0 and padded with IGNORE."""
    rows = [[*tokenizer.encode(t), 0] for t in texts]
    longest = max(map(len, rows))
    if longest > context + 1:
        raise ValueError(f"a document needs {longest} tokens; the context is {context}")
    return torch.tensor([r + [IGNORE] * (longest - len(r)) for r in rows])


def loss_of(model: GPT, batch: torch.Tensor) -> torch.Tensor:
    """Mean next-token loss, ignoring padding."""
    inputs = batch[:, :-1].clamp(min=0)
    return F.cross_entropy(model(inputs).flatten(0, 1), batch[:, 1:].flatten(), ignore_index=IGNORE)


def train(model: GPT, data: torch.Tensor, settings: Settings, seed: int) -> list[float]:
    order = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
    )
    losses = []
    model.train()
    for step in range(settings.steps):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, settings)
        batch = data[torch.randint(len(data), (settings.batch,), generator=order)]
        loss = loss_of(model, batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss became {loss.item()} at step {step}")
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip)
        optimizer.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def complete(model: GPT, tokenizer: Tokenizer, prompts: list[str]) -> list[str]:
    """Greedy continuation of each prompt until the end token or a full context."""
    model.eval()
    out = []
    for text in prompts:
        ids = tokenizer.encode(text)
        start = len(ids)
        while len(ids) < model.config.context:
            chosen = int(next_token(model(torch.tensor([ids]))[:, -1])[0])
            if chosen == 0:
                break
            ids.append(chosen)
        out.append(tokenizer.decode(ids[start:]))
    return out


def score(problem: Problem, output: str) -> dict[str, bool]:
    """Is the final answer right, and does every line keep the solution?"""
    lines = output.strip().split("\n")
    a, b, c, d = problem
    truth = (d - b) // (a - c)
    answer = lines[-1] == f"x={truth}"
    valid = True
    for line in lines:
        try:
            equation, _ = parse_linear(line)
            valid = valid and equation.solve() == truth
        except ValueError:
            valid = False
    return {"answer": answer, "all_lines_valid": valid}


def evaluate(
    model: GPT, tokenizer: Tokenizer, problems: list[Problem], steps: bool
) -> dict[str, object]:
    with torch.no_grad():
        model.eval()
        texts = [prompt(p) + solution(p, steps) for p in problems]
        perplexity = math.exp(
            loss_of(model, encode_documents(tokenizer, texts, model.config.context)).item()
        )
    outputs = complete(model, tokenizer, [prompt(p) for p in problems])
    scores = [score(p, o) for p, o in zip(problems, outputs, strict=True)]
    failures = [
        {"problem": prompt(p).strip(), "output": o, "expected": solution(p, steps)}
        for p, o, s in zip(problems, outputs, scores, strict=True)
        if not s["answer"]
    ]
    return {
        "perplexity": perplexity,
        "answer_accuracy": sum(s["answer"] for s in scores) / len(scores),
        "all_lines_valid": sum(s["all_lines_valid"] for s in scores) / len(scores),
        "failures": failures[:5],
    }


def save(path: Path, model: GPT, tokenizer: Tokenizer) -> None:
    torch.save(
        {
            "config": asdict(model.config),
            "weights": model.state_dict(),
            "pieces": list(tokenizer.pieces),
            "merges": [list(m) for m in tokenizer.merges],
        },
        path,
    )


def load(path: Path) -> tuple[GPT, Tokenizer]:
    blob = torch.load(path, weights_only=True)  # never unpickle arbitrary objects
    model = GPT(Config(**blob["config"]))
    model.load_state_dict(blob["weights"])
    merges = tuple((a, b) for a, b in blob["merges"])
    return model, Tokenizer(tuple(blob["pieces"]), merges)
