"""Section 6, large language models, at the size a 2-core CPU can train. Several minutes."""

import copy
import json

import torch
from torch.nn import functional as F

from atlas.checker import ocr
from atlas.llm.bpe import Tokenizer
from atlas.llm.data import Problem, problems, prompt, solution, splits
from atlas.llm.decoding import answer_json, sample_many, speculative
from atlas.llm.lora import log_prob, trainable
from atlas.llm.model import GPT, Config
from atlas.llm.prompting import STYLES, Message, Tool, few_shot, parse_call, render
from atlas.llm.train import (
    IGNORE,
    Settings,
    complete,
    encode_documents,
    load,
    loss_of,
    score,
    train,
)
from atlas.llm.variants import (
    ImageSolver,
    distil_loss,
    policy_gradient_loss,
    qlora,
    training_cost,
    with_experts,
    with_window,
)
from atlas.llm.verify import choose, process_reward, solves
from measure_p4 import DATA_SEED, TEST, TRAIN
from record import ROOT, record

N = 300  # test problems per check


def accuracy(model: GPT, tok: Tokenizer, items: list[Problem], text: object = prompt) -> float:
    outputs = complete(model, tok, [text(p) for p in items])  # type: ignore[operator]
    return sum(score(p, o)["answer"] for p, o in zip(items, outputs, strict=True)) / len(items)


def main() -> None:
    torch.set_num_threads(1)
    base, tok = load(ROOT / "data" / "models" / "with_steps-0.pt")
    data = splits(DATA_SEED, TRAIN, TEST)
    test, harder, old = data["test"][:N], data["harder"][:N], data["train"]
    out: dict[str, object] = {}
    context = base.config.context

    def docs(items: list[Problem], steps: bool = True) -> torch.Tensor:
        return encode_documents(tok, [prompt(p) + solution(p, steps) for p in items], context)

    # Prompting: examples before the question, for a model that was never trained to use them.
    shot = data["valid"][:1]
    out["few_shot"] = {
        "no_examples": accuracy(base, tok, test[:100]),
        "one_example": accuracy(base, tok, test[:100], lambda p: few_shot(shot, p)),
    }

    # SFT with instructions.
    tuned = copy.deepcopy(base)
    texts = []
    for i, p in enumerate(old[:8000]):
        steps = i % 2 == 0
        texts.append(("++" if steps else "==") + prompt(p) + solution(p, steps))
    train(
        tuned, encode_documents(tok, texts, context), Settings(steps=1200, lr=1e-3, warmup=100), 0
    )
    followed = {}
    for system, marker in STYLES.items():
        replies = complete(
            tuned,
            tok,
            [render([Message("system", system), Message("user", prompt(p))]) for p in test[:200]],
        )
        wanted_lines = 3 if marker == "++" else 1
        followed[system] = {
            "right_format": sum(len(r.strip().split("\n")) == wanted_lines for r in replies) / 200,
            "right_answer": sum(score(p, r)["answer"] for p, r in zip(test, replies, strict=False))
            / 200,
        }
    out["instruction_tuning"] = followed

    answer_only, tok_a = load(ROOT / "data" / "models" / "answer_only-0.pt")
    replies = [answer_json(answer_only, tok_a, prompt(p)) for p in test[:100]]
    out["forced_json"] = {
        "valid_json": sum("x" in json.loads(r) for r in replies) / 100,
        "right_answer": sum(
            json.loads(r)["x"] == (p[3] - p[1]) // (p[0] - p[2])
            for p, r in zip(test, replies, strict=False)
        )
        / 100,
    }
    tool = Tool("check_working", {"question": str, "line": str})
    good = json.dumps({"name": tool.name, "arguments": {"question": "2x=4", "line": "x=2"}})
    rejected = 0
    bad = [
        "not json",
        '{"name":"rm","arguments":{}}',
        '{"name":"check_working","arguments":{"question":1}}',
    ]
    for text in bad:
        try:
            parse_call(text, [tool])
        except ValueError:
            rejected += 1
    out["tool_calls"] = {"good_accepted": parse_call(good, [tool])[0], "bad_rejected": rejected}

    # Data mixture: the untested step from P7. Old and new problems together.
    seen_harder = set(data["harder"])
    fresh = [p for p in problems(6000, 21, 15, 20, 40) if p[0] > 9 and p not in seen_harder][:3000]
    mixed = copy.deepcopy(base)
    blend = [*old[:3000], *fresh]
    torch.manual_seed(0)
    train(mixed, docs(blend), Settings(steps=1500, lr=1e-3, warmup=100), 0)
    out["mixed_old_and_new_data"] = {
        "before": {"old": accuracy(base, tok, test), "harder": accuracy(base, tok, harder)},
        "after": {"old": accuracy(mixed, tok, test), "harder": accuracy(mixed, tok, harder)},
    }

    # QLoRA on the new numbers.
    adapter = qlora(base, bits=4, rank=4)
    train(adapter, docs(blend), Settings(steps=600, lr=3e-3, warmup=50), 0)
    out["qlora"] = {
        "trainable": trainable(adapter),
        "old": accuracy(adapter, tok, test),
        "harder": accuracy(adapter, tok, harder),
    }

    # Distillation into a model about a quarter of the size.
    small_config = Config(vocab=base.config.vocab, context=context, layers=2, heads=4, width=64)
    batch = docs(old[:8000])
    results = {}
    for name, use_teacher in (("alone", False), ("distilled", True)):
        torch.manual_seed(0)
        student = GPT(small_config)
        opt = torch.optim.AdamW(student.parameters(), 3e-3)
        gen = torch.Generator().manual_seed(0)
        for _ in range(1500):
            rows = batch[torch.randint(len(batch), (64,), generator=gen)]
            inputs, targets = rows[:, :-1].clamp(min=0), rows[:, 1:]
            if use_teacher:
                with torch.no_grad():
                    teacher = base(inputs)
                loss = distil_loss(student(inputs), teacher, targets)
            else:
                loss = loss_of(student, rows)
            opt.zero_grad()
            loss.backward()
            opt.step()
        results[name] = accuracy(student, tok, test)
        if use_teacher:
            draft = student.eval()
    out["distillation"] = results | {"student_parameters": draft.parameter_count()}

    # Speculative decoding with that student as the draft.
    calls = tokens = 0
    same = True
    for p in test[:100]:
        got, n = speculative(base, draft, tok.encode(prompt(p)), 40)
        calls, tokens = calls + n, tokens + len(got)
        same = same and tok.decode(got) == complete(base, tok, [prompt(p)])[0]
    out["speculative"] = {"tokens_per_target_call": tokens / calls, "same_as_greedy": same}

    # Verifier and search at test time.
    sample = harder[:100]
    greedy = complete(mixed, tok, [prompt(p) for p in sample])
    searched = [
        choose(p, sample_many(mixed, tok, prompt(p), 16, 0.7, i)) for i, p in enumerate(sample)
    ]
    out["search_with_verifier"] = {
        "greedy": sum(solves(p, o) for p, o in zip(sample, greedy, strict=True)) / 100,
        "best_of_16": sum(solves(p, o) for p, o in zip(sample, searched, strict=True)) / 100,
        "greedy_process_reward": sum(map(process_reward, sample, greedy)) / 100,
    }

    # RL with a verifier reward (clipped policy gradient), from the mixed model.
    policy = copy.deepcopy(mixed)
    opt = torch.optim.AdamW(policy.parameters(), 2e-5)
    rl_items = fresh[:64]
    for step in range(25):
        p = rl_items[step % 64]
        texts = sample_many(policy, tok, prompt(p), 16, 1.0, step)
        rows = encode_documents(
            tok,
            [prompt(p) + t for t in texts if len(tok.encode(prompt(p) + t)) <= context],
            context,
        )
        rewards = torch.tensor(
            [
                process_reward(p, t) + solves(p, t)
                for t in texts
                if len(tok.encode(prompt(p) + t)) <= context
            ]
        )
        lengths = torch.full((len(rows),), len(tok.encode(prompt(p))))
        with torch.no_grad():
            before = log_prob(policy, rows, lengths)
        for _ in range(2):
            loss = policy_gradient_loss(log_prob(policy, rows, lengths), rewards, before)
            opt.zero_grad()
            loss.backward()
            opt.step()
    out["reward_tuning_harder"] = {
        "before": accuracy(mixed, tok, harder),
        "after": accuracy(policy, tok, harder),
    }

    # Architecture variants.
    experts = with_experts(base)
    train(experts, batch, Settings(steps=600, lr=1e-3, warmup=50), 0)
    out["mixture_of_experts_accuracy"] = accuracy(experts, tok, test)
    out["sliding_window_accuracy"] = {
        w: accuracy(with_window(base, w), tok, test[:100]) for w in (8, 16, 48)
    }

    # Multimodal: read the equation from a picture.
    pictures = old[:600]
    images = []
    for p in pictures:
        line = ocr.render([prompt(p).strip()], ocr.TRAIN_FONTS[0])
        tiles = ocr.segment(line)[0][:12]
        flat = torch.zeros(12, tiles[0].size)
        flat[: len(tiles)] = torch.stack([torch.from_numpy(t).flatten() for t in tiles])
        images.append(flat.flatten())
    seen_images = torch.stack(images)
    torch.manual_seed(0)
    solver = ImageSolver(copy.deepcopy(base), seen_images.shape[1])
    codes = encode_documents(tok, [solution(p, False) for p in pictures], context)
    codes = torch.cat([torch.full((len(codes), 1), tok.encode("\n")[0]), codes.clamp(min=0)], 1)
    opt = torch.optim.AdamW(solver.parameters(), 1e-3)
    for _ in range(600):
        rows = torch.randint(500, (64,))
        scores = solver(seen_images[rows], codes[rows][:, :-1])
        target = codes[rows][:, 1:].clone()
        target[:, 1:][target[:, 1:] == 0] = IGNORE
        opt.zero_grad()
        F.cross_entropy(scores.flatten(0, 1), target.flatten(), ignore_index=IGNORE).backward()
        opt.step()
    with torch.no_grad():
        written = codes[500:, :1]
        for _ in range(codes.shape[1] - 1):
            written = torch.cat([written, solver(seen_images[500:], written)[:, -1:].argmax(-1)], 1)
    out["multimodal_answer_from_picture"] = float(
        sum(
            tok.decode([t for t in row if t]).strip() == solution(p, False).strip()
            for row, p in zip(written.tolist(), pictures[500:], strict=True)
        )
        / 100
    )

    params = base.parameter_count()
    out["cost_model_example"] = training_cost(12 * 10**7, 3e9, 1e14, 2.0) | {
        "assumed": "120M params, 3B tokens, 100 TFLOP/s, $2/hour"
    }
    out["base_parameters"] = params
    record("s6", {"seed": 0, "base_model": "with_steps-0", "test_problems": N}, out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
