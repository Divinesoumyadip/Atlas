"""P4: train the tiny model with and without written steps, then test unseen equations.

usage: measure_p4.py [--time-only]
"""

import json
import sys
import time

import torch

from atlas.llm.bpe import Tokenizer
from atlas.llm.data import prompt, solution, splits
from atlas.llm.model import GPT, Config
from atlas.llm.train import Settings, encode_documents, evaluate, save, train
from record import ROOT, record

SEEDS = [0, 1, 2]
TRAIN, TEST, DATA_SEED, MERGES = 20_000, 500, 7, 30
SHAPE = {"context": 48, "layers": 3, "heads": 4, "width": 128}


def main() -> None:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data = splits(DATA_SEED, TRAIN, TEST)
    settings = Settings()
    (ROOT / "data" / "models").mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict[str, object]]] = {}
    for variant, steps in (("with_steps", True), ("answer_only", False)):
        texts = [prompt(p) + solution(p, steps) for p in data["train"]]
        tokenizer = Tokenizer.train(texts, MERGES)
        encoded = encode_documents(tokenizer, texts, SHAPE["context"])
        results[variant] = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = GPT(Config(vocab=tokenizer.size, **SHAPE))
            if "--time-only" in sys.argv:
                start = time.perf_counter()
                train(model, encoded, Settings(steps=50, warmup=10), seed)
                print(
                    f"{(time.perf_counter() - start) / 50:.3f} s/step, "
                    f"{model.parameter_count()} parameters, vocab {tokenizer.size}"
                )
                return
            start = time.perf_counter()
            losses = train(model, encoded, settings, seed)
            run: dict[str, object] = {
                "seed": seed,
                "parameters": model.parameter_count(),
                "vocab": tokenizer.size,
                "train_seconds": round(time.perf_counter() - start),
                "loss_every_500": [round(x, 4) for x in losses[::500]] + [round(losses[-1], 4)],
            }
            for name in ("valid", "test", "harder"):
                run[name] = evaluate(model, tokenizer, data[name], steps)
            save(ROOT / "data" / "models" / f"{variant}-{seed}.pt", model, tokenizer)
            results[variant].append(run)
            print(
                variant,
                json.dumps({k: v for k, v in run.items() if k != "loss_every_500"}),
                flush=True,
            )
            record(
                "p4",
                {
                    "seeds": SEEDS,
                    "data_seed": DATA_SEED,
                    "train": TRAIN,
                    "test": TEST,
                    "merges": MERGES,
                    **SHAPE,
                    **vars(settings),
                },
                results,
            )


if __name__ == "__main__":
    main()
