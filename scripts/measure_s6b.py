"""Section 6, the rest: chat API, scaling, preference reward model and a gated pipeline."""

import copy
import json
import tempfile
from pathlib import Path

import torch
from fastapi.testclient import TestClient

from atlas.llm.chat import ask, chat_app
from atlas.llm.data import Problem, prompt, solution, splits
from atlas.llm.lora import dpo_loss, log_prob
from atlas.llm.model import GPT, Config
from atlas.llm.reward import features, fit_reward, pair_accuracy, power_law
from atlas.llm.train import Settings, encode_documents, load, loss_of, save, score, train
from atlas.llm.verify import solves
from atlas.ops.registry import Registry
from measure_p4 import DATA_SEED, TEST, TRAIN
from measure_s6 import accuracy
from record import ROOT, record


def spoil(p: Problem) -> str:
    """The same working with the final answer off by one: the rejected half of a pair."""
    lines = solution(p, True).rstrip("\n").split("\n")
    left, right = lines[-1].split("=")
    lines[-1] = f"{left}={int(right) + 1}"
    return "\n".join(lines) + "\n"


def main() -> None:
    torch.set_num_threads(1)
    base, tok = load(ROOT / "data" / "models" / "with_steps-0.pt")
    data = splits(DATA_SEED, TRAIN, TEST)
    train_items, test = data["train"], data["test"][:200]
    context = base.config.context
    out: dict[str, object] = {}

    def docs(items: list[Problem], text: object = None) -> torch.Tensor:
        write = text or (lambda p: solution(p, True))
        return encode_documents(tok, [prompt(p) + write(p) for p in items], context)  # type: ignore[operator]

    with TestClient(chat_app(base, tok)) as client:
        replies = [ask(client, prompt(p).strip()) for p in test[:50]]
        out["chat_api_right_answer"] = (
            sum(score(p, r)["answer"] for p, r in zip(test, replies, strict=False)) / 50
        )
        bad = client.post("/v1/chat/completions", json={"messages": []})
        out["chat_api_rejects_empty"] = bad.status_code == 422

    # Scaling: three sizes by three training lengths, loss on unseen problems.
    held_out, grid = docs(test), []
    for width in (32, 64, 128):
        for steps in (200, 400, 800):
            torch.manual_seed(0)
            model = GPT(Config(base.config.vocab, context, layers=2, heads=4, width=width))
            train(model, docs(train_items[:8000]), Settings(steps=steps, lr=3e-3, warmup=50), 0)
            with torch.no_grad():
                held = float(loss_of(model.eval(), held_out))
            grid.append(
                {
                    "parameters": model.parameter_count(),
                    "steps": steps,
                    "loss": held,
                    "compute": model.parameter_count() * steps,
                }
            )
    _, exponent = power_law([g["compute"] for g in grid], [g["loss"] for g in grid])
    out["scaling"] = {"grid": grid, "loss_falls_as_compute_to_the_minus": exponent}

    # A reward model from preference pairs: right working preferred over a wrong final line.
    seen, unseen = train_items[:2000], test
    head = fit_reward(
        features(base, docs(seen).clamp(min=0)), features(base, docs(seen, spoil).clamp(min=0))
    )
    out["reward_model_pair_accuracy_unseen"] = pair_accuracy(
        head,
        features(base, docs(unseen).clamp(min=0)),
        features(base, docs(unseen, spoil).clamp(min=0)),
    )

    # Post-training pipeline: supervised tuning, then preferences, each gated before going live.
    with tempfile.TemporaryDirectory() as tmp:
        registry = Registry(Path(tmp) / "registry")
        stages = []

        def release(name: str, model: GPT) -> None:
            path = Path(tmp) / f"{name}.pt"
            save(path, model, tok)
            right = sum(solves(p, o) for p, o in zip(test, outputs(model), strict=True)) / len(test)
            version = registry.add(path, {"solved": right})
            try:
                registry.promote(version, "solved", tolerance=0.0)
                stages.append({"stage": name, "solved": right, "promoted": True})
            except ValueError:
                stages.append({"stage": name, "solved": right, "promoted": False})

        def outputs(model: GPT) -> list[str]:
            from atlas.llm.train import complete

            return complete(model, tok, [prompt(p) for p in test])

        release("base", base)
        sft = copy.deepcopy(base)
        train(sft, docs(train_items[:6000]), Settings(steps=300, lr=3e-4, warmup=30), 0)
        release("supervised", sft)
        preferred = copy.deepcopy(sft)
        reference = copy.deepcopy(sft).eval()
        opt = torch.optim.AdamW(preferred.parameters(), 1e-5)
        chosen, rejected = docs(train_items[:512]), docs(train_items[:512], spoil)
        lengths = torch.tensor([len(tok.encode(prompt(p))) for p in train_items[:512]])
        for step in range(60):
            rows = torch.arange(step * 32, step * 32 + 32) % 512
            with torch.no_grad():
                ref_good = log_prob(reference, chosen[rows], lengths[rows])
                ref_bad = log_prob(reference, rejected[rows], lengths[rows])
            good = log_prob(preferred, chosen[rows], lengths[rows])
            worse = log_prob(preferred, rejected[rows], lengths[rows])
            loss = dpo_loss(good, worse, ref_good, ref_bad)
            opt.zero_grad()
            loss.backward()
            opt.step()
        release("preference", preferred)
        out["post_training_pipeline"] = stages
    out["base_accuracy"] = accuracy(base, tok, test)
    record("s6b", {"seed": 0, "base_model": "with_steps-0"}, out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
