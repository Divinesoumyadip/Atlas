"""Where do the saved P4 models fail? Splits test accuracy by the pattern seen in the failures."""

import json

from atlas.llm.data import prompt, splits
from atlas.llm.train import complete, load, score
from measure_p4 import DATA_SEED, SEEDS, TEST, TRAIN
from record import ROOT, record


def main() -> None:
    test = splits(DATA_SEED, TRAIN, TEST)["test"]
    out: dict[str, list[dict[str, float]]] = {}
    for variant in ("with_steps", "answer_only"):
        out[variant] = []
        for seed in SEEDS:
            model, tokenizer = load(ROOT / "data" / "models" / f"{variant}-{seed}.pt")
            outputs = complete(model, tokenizer, [prompt(p) for p in test])
            groups: dict[str, list[bool]] = {"a_minus_c_is_1": [], "a_minus_c_above_1": []}
            for p, o in zip(test, outputs, strict=True):
                key = "a_minus_c_is_1" if p[0] - p[2] == 1 else "a_minus_c_above_1"
                groups[key].append(score(p, o)["answer"])
            out[variant].append(
                {k: sum(v) / len(v) for k, v in groups.items()}
                | {f"n_{k}": len(v) for k, v in groups.items()}
            )
    record("p4_failures", {"data_seed": DATA_SEED, "seeds": SEEDS}, out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
