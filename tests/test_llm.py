from pathlib import Path

import pytest
import torch

from atlas.llm.bpe import Tokenizer
from atlas.llm.data import problems, prompt, solution, splits
from atlas.llm.model import GPT, GPU_CONFIG, Config, next_token
from atlas.llm.train import (
    Settings,
    encode_documents,
    evaluate,
    learning_rate,
    load,
    save,
    score,
    train,
)

SMALL = {"context": 48, "layers": 1, "heads": 2, "width": 32}


def make(texts: list[str]) -> tuple[GPT, Tokenizer]:
    torch.manual_seed(0)
    tokenizer = Tokenizer.train(texts, 10)
    return GPT(Config(vocab=tokenizer.size, **SMALL)), tokenizer


def test_tokenizer_round_trips_and_keeps_digits_apart() -> None:
    texts = [prompt(p) + solution(p, True) for p in problems(200, 0)]
    tokenizer = Tokenizer.train(texts, 30)
    for text in texts[:20]:
        assert tokenizer.decode(tokenizer.encode(text)) == text
    assert len(tokenizer.encode(texts[0])) < len(texts[0])
    assert all(len(p) == 1 for p in tokenizer.pieces[1:] if any(c.isdigit() for c in p))
    assert Tokenizer.train(["ab"], 5).size == 3  # nothing repeats, so nothing merges
    with pytest.raises(ValueError):
        tokenizer.encode("y")
    with pytest.raises(ValueError):
        Tokenizer.train([], 1)


def test_a_prompt_tokenises_as_it_does_inside_a_document() -> None:
    # Regression: merges across the newline once made the model fail on unseen prompts.
    found = problems(500, 2)
    for steps in (True, False):
        texts = [prompt(p) + solution(p, steps) for p in found]
        tokenizer = Tokenizer.train(texts, 30)
        for p, text in zip(found, texts, strict=True):
            head = tokenizer.encode(prompt(p))
            assert tokenizer.encode(text)[: len(head)] == head


def test_generated_solutions_are_correct() -> None:
    for p in problems(300, 1):
        for steps in (True, False):
            assert score(p, solution(p, steps)) == {"answer": True, "all_lines_valid": True}
    assert score((5, -7, 2, 8), "3x=1\nx=5\n") == {"answer": True, "all_lines_valid": False}
    assert score((5, -7, 2, 8), "junk") == {"answer": False, "all_lines_valid": False}


def test_splits_share_no_equation() -> None:
    parts = splits(0, 500, 100)
    sets = [set(v) for v in parts.values()]
    assert sum(map(len, sets)) == len(set().union(*sets)) == 800
    with pytest.raises(ValueError):
        problems(10_000, 0, max_a=2, max_x=1, max_b=1)


def test_the_model_cannot_look_ahead() -> None:
    model = GPT(Config(vocab=11, **SMALL)).eval()
    ids = torch.arange(1, 9)[None]
    changed = ids.clone()
    changed[0, -1] = 10
    torch.testing.assert_close(model(ids)[:, :-1], model(changed)[:, :-1])
    with pytest.raises(ValueError):
        model(torch.zeros(1, 49, dtype=torch.long))
    with pytest.raises(ValueError):
        Config(vocab=5, width=10, heads=3)


def test_gpu_config_is_under_a_billion_parameters() -> None:
    with torch.device("meta"):
        count = GPT(GPU_CONFIG).parameter_count()
    assert 100_000_000 < count < 1_000_000_000


def test_sampling() -> None:
    logits = torch.tensor([[0.0, 5.0, 1.0]])
    assert next_token(logits).item() == 1
    assert next_token(logits, temperature=1.0, top_k=1).item() == 1
    assert next_token(logits, temperature=1.0, top_p=0.5).item() == 1
    draws = {
        next_token(logits, temperature=5.0, generator=torch.Generator().manual_seed(i)).item()
        for i in range(50)
    }
    assert len(draws) > 1
    with pytest.raises(ValueError):
        next_token(logits, top_p=0)


def test_training_lowers_loss_and_checkpoints_reload(tmp_path: Path) -> None:
    parts = problems(64, 0)
    texts = [prompt(p) + solution(p, True) for p in parts]
    model, tokenizer = make(texts)
    data = encode_documents(tokenizer, texts, 48)
    settings = Settings(steps=30, batch=16, warmup=5)
    losses = train(model, data, settings, 0)
    assert losses[-1] < losses[0] - 0.5
    report = evaluate(model, tokenizer, parts[:4], True)
    assert 0 <= float(str(report["answer_accuracy"])) <= 1
    save(tmp_path / "m.pt", model, tokenizer)
    again, same = load(tmp_path / "m.pt")
    assert same == tokenizer
    torch.testing.assert_close(
        again.eval()(data[:2, :-1].clamp(min=0)), model(data[:2, :-1].clamp(min=0))
    )
    assert learning_rate(0, settings) < learning_rate(4, settings) == settings.lr
    assert learning_rate(30, settings) == pytest.approx(0)
    with pytest.raises(ValueError):
        encode_documents(tokenizer, texts, 5)
    with pytest.raises(RuntimeError):
        train(model, data, Settings(steps=20, lr=1e30, warmup=1, clip=1e30), 0)
