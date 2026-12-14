"""P12: does writing numbers with the lowest digit first help the model extrapolate?

Hypothesis: arithmetic carries run from low digits to high, so reversed digits should help on
numbers larger than those seen in training. The baseline arm is the P4 with-steps runs.
"""

import re

import torch

from atlas.llm.bpe import Tokenizer
from atlas.llm.data import Problem, prompt, solution, splits
from atlas.llm.model import GPT, Config
from atlas.llm.train import Settings, complete, encode_documents, save, score, train
from measure_p4 import DATA_SEED, SEEDS, SHAPE, TEST, TRAIN
from record import ROOT, record


def flip(text: str) -> str:
    """Reverse the digits inside every number. Applying it twice gives the text back."""
    return re.sub(r"\d+", lambda m: m[0][::-1], text)


def accuracy(model: GPT, tokenizer: Tokenizer, problems: list[Problem]) -> float:
    outputs = complete(model, tokenizer, [flip(prompt(p)) for p in problems])
    return sum(score(p, flip(o))["answer"] for p, o in zip(problems, outputs, strict=True)) / len(
        problems
    )


def main() -> None:
    torch.set_num_threads(1)
    data = splits(DATA_SEED, TRAIN, TEST)
    texts = [flip(prompt(p) + solution(p, True)) for p in data["train"]]
    tokenizer = Tokenizer.train(texts, 30)
    encoded = encode_documents(tokenizer, texts, SHAPE["context"])
    runs = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = GPT(Config(vocab=tokenizer.size, **SHAPE))
        train(model, encoded, Settings(), seed)
        save(ROOT / "data" / "models" / f"reversed-{seed}.pt", model, tokenizer)
        run = {name: accuracy(model, tokenizer, data[name]) for name in ("test", "harder")}
        runs.append({"seed": seed} | run)
        print(runs[-1], flush=True)
        record(
            "p12",
            {"seeds": SEEDS, "data_seed": DATA_SEED, "arm": "reversed_digits"},
            {"reversed_digits": runs},
        )


if __name__ == "__main__":
    main()
