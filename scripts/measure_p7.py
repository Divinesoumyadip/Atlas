"""P7: teach the P4 models larger numbers with LoRA or full fine-tuning, then DPO; hint RL."""

import copy
from pathlib import Path

import numpy as np
import torch

from atlas.llm.bpe import Tokenizer
from atlas.llm.data import Problem, problems, prompt, solution, splits
from atlas.llm.fast import generate
from atlas.llm.lora import add_lora, dpo_loss, log_prob, merge_lora, trainable
from atlas.llm.model import GPT
from atlas.llm.train import IGNORE, Settings, encode_documents, load, save, score, train
from atlas.rl import hints
from measure_p4 import DATA_SEED, SEEDS, TEST, TRAIN
from record import ROOT, record


def accuracy(model: GPT, tok: Tokenizer, items: list[Problem]) -> tuple[float, list[str]]:
    by_length: dict[int, list[int]] = {}
    encoded = [tok.encode(prompt(p)) for p in items]
    for i, ids in enumerate(encoded):
        by_length.setdefault(len(ids), []).append(i)
    outputs = [""] * len(items)
    for group in by_length.values():
        for i, ids in zip(group, generate(model, [encoded[i] for i in group], 40), strict=True):
            outputs[i] = tok.decode(ids)
    right = sum(score(p, o)["answer"] for p, o in zip(items, outputs, strict=True))
    return right / len(items), outputs


def preference(model: GPT, tok: Tokenizer, items: list[Problem], seed: int, steps: int) -> GPT:
    """DPO: prefer the correct working over the model's own wrong output."""
    _, outputs = accuracy(model, tok, items)
    pairs = [(p, o) for p, o in zip(items, outputs, strict=True) if not score(p, o)["answer"]]
    context = model.config.context

    def room(p: Problem, text: str) -> str:
        ids = tok.encode(prompt(p) + text)[:context]
        return tok.decode(ids)

    chosen = encode_documents(tok, [prompt(p) + solution(p, True) for p, _ in pairs], context)
    rejected = encode_documents(tok, [room(p, o) for p, o in pairs], context)
    lengths = torch.tensor([len(tok.encode(prompt(p))) for p, _ in pairs])
    reference = copy.deepcopy(model).eval()
    policy = copy.deepcopy(model).train()
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=5e-4)
    order = torch.Generator().manual_seed(seed)
    assert IGNORE < 0
    for _ in range(steps):
        b = torch.randint(len(pairs), (32,), generator=order)
        with torch.no_grad():
            ref = (
                log_prob(reference, chosen[b], lengths[b]),
                log_prob(reference, rejected[b], lengths[b]),
            )
        loss = dpo_loss(
            log_prob(policy, chosen[b], lengths[b]), log_prob(policy, rejected[b], lengths[b]), *ref
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return policy


def rl() -> dict[str, object]:
    def value(choose: object) -> float:
        return float(np.mean([hints.expected_return(choose, m) for m in range(3)]))

    out: dict[str, list[float]] = {"random": [], "fixed_rule": [], "bandit": [], "q_learning": []}
    for seed in range(5):
        rng = np.random.default_rng(seed)

        def pick(m: int, u: int, rng: np.random.Generator = rng) -> int:
            return int(rng.integers(4))

        out["random"].append(float(np.mean([value(pick) for _ in range(200)])))
        out["fixed_rule"].append(value(lambda m, u: 0))
        b = hints.bandit(20_000, seed)
        out["bandit"].append(value(lambda m, u, b=b: int(b[m].argmax())))
        q = hints.q_learning(100_000, seed)
        out["q_learning"].append(value(lambda m, u, q=q: int(q[m, u].argmax())))
    result: dict[str, object] = {
        k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in out.items()
    }
    result["optimal"] = float(np.mean([hints.optimal_return(m) for m in range(3)]))
    return result


def main() -> None:
    torch.set_num_threads(1)
    base_data = splits(DATA_SEED, TRAIN, TEST)
    held = set(base_data["harder"]) | set(base_data["test"])
    extra = [p for p in problems(12_000, 99, 15, 20, 40) if p not in held and p[0] > 9]
    runs = []
    for seed in SEEDS:
        base, tok = load(ROOT / "data" / "models" / f"with_steps-{seed}.pt")
        texts = [prompt(p) + solution(p, True) for p in extra]
        encoded = encode_documents(tok, texts, base.config.context)
        torch.manual_seed(seed)
        lora = add_lora(base)
        train(lora, encoded, Settings(steps=600, lr=1e-2, warmup=50), seed)
        full = copy.deepcopy(base)
        train(full, encoded, Settings(steps=600, lr=1e-3, warmup=50), seed)
        short = add_lora(base)
        train(short, encoded, Settings(steps=200, lr=1e-2, warmup=20), seed)
        dpo = preference(short, tok, extra[:600], seed, 100)
        arms = {
            "base": base,
            "lora": lora,
            "full_finetune": full,
            "lora_short": short,
            "lora_short_dpo": dpo,
        }
        run: dict[str, object] = {
            "seed": seed,
            "lora_trainable": trainable(lora),
            "full_trainable": trainable(full),
        }
        for name, model in arms.items():
            run[name] = {s: accuracy(model, tok, base_data[s])[0] for s in ("test", "harder")}
        save(Path(ROOT / "data" / "models" / f"tuned-{seed}.pt"), merge_lora(lora), tok)
        runs.append(run)
        print(run, flush=True)
    result = {"runs": runs, "hint_selection": rl()}
    print(result["hint_selection"])
    record("p7", {"seeds": SEEDS, "finetune_problems": len(extra), "lora_rank": 4}, result)


if __name__ == "__main__":
    main()
