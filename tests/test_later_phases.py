from pathlib import Path

import numpy as np
import pytest
import torch

from atlas.llm.bpe import Tokenizer
from atlas.llm.data import problems, prompt
from atlas.llm.fast import float_bytes, generate, quantise
from atlas.llm.lora import add_lora, dpo_loss, log_prob, merge_lora, trainable
from atlas.llm.model import GPT, Config
from atlas.llm.train import complete
from atlas.media.examples import worked_example
from atlas.media.speech import log_mel, synthesise
from atlas.ops.registry import Registry
from atlas.ops.release import in_canary, population_stability
from atlas.rl import hints
from measure_p12 import flip


def model() -> GPT:
    torch.manual_seed(0)
    return GPT(Config(vocab=20, context=16, layers=2, heads=2, width=16)).eval()


def test_cache_and_batching_give_the_same_tokens() -> None:
    texts = [prompt(p) for p in problems(50, 0)]
    tokenizer = Tokenizer.train(texts, 5)
    torch.manual_seed(1)
    m = GPT(Config(vocab=tokenizer.size, context=32, layers=2, heads=2, width=32))
    same = [t for t in texts if len(tokenizer.encode(t)) == len(tokenizer.encode(texts[0]))][:4]
    batched = generate(m, [tokenizer.encode(t) for t in same], 40)
    assert [tokenizer.decode(o) for o in batched] == complete(m, tokenizer, same)
    with pytest.raises(ValueError):
        generate(m, [[1], [1, 2]], 3)


def test_quantisation_shrinks_weights() -> None:
    m = model()
    small, size = quantise(m, 8)
    assert size < float_bytes(m) / 3
    ids = torch.arange(1, 9)[None]
    torch.testing.assert_close(small(ids), m(ids), atol=0.05, rtol=0)
    with pytest.raises(ValueError):
        quantise(m, 1)


def test_lora_starts_unchanged_trains_little_and_merges() -> None:
    base, ids = model(), torch.arange(1, 9)[None]
    adapted = add_lora(base, rank=2)
    torch.testing.assert_close(adapted(ids), base(ids))
    assert 0 < trainable(adapted) < trainable(base)
    with torch.no_grad():
        for name, p in adapted.named_parameters():
            if name.endswith(".b"):
                p += 0.1
    assert not torch.allclose(adapted(ids), base(ids))
    torch.testing.assert_close(merge_lora(adapted)(ids), adapted(ids))
    with pytest.raises(ValueError):
        add_lora(base, rank=0)


def test_dpo_rewards_the_preferred_answer() -> None:
    zero = torch.zeros(1)
    assert dpo_loss(zero + 5, zero, zero, zero) < dpo_loss(zero, zero + 5, zero, zero)
    scores = log_prob(model(), torch.tensor([[1, 2, 3, 0]]), torch.tensor([2]))
    assert scores.shape == (1,) and scores.item() < 0


def test_hint_learning_approaches_the_best_policy() -> None:
    best = np.mean([hints.optimal_return(m) for m in range(3)])
    q = hints.q_learning(20_000, 0)
    learned = np.mean(
        [hints.expected_return(lambda m, u: int(q[m, u].argmax()), m) for m in range(3)]
    )
    fixed = np.mean([hints.expected_return(lambda m, u: 0, m) for m in range(3)])
    assert fixed < learned <= best + 1e-9
    value = hints.bandit(5000, 0)
    assert [int(value[m].argmax()) for m in range(3)] == [0, 3, 2]


def test_speech_has_a_spectrogram() -> None:
    samples, rate = synthesise("seven")
    assert log_mel(samples, rate).shape == (24, 32)
    with pytest.raises(ValueError):
        log_mel(np.zeros(100), rate)
    with pytest.raises(ValueError):
        synthesise("x", voice="en;rm -rf")


def test_examples_are_checked() -> None:
    example = worked_example("brackets", 3)
    assert len(example["steps"]) == 3  # type: ignore[arg-type]


def test_registry_gate_rollback_and_tampering(tmp_path: Path) -> None:
    registry = Registry(tmp_path / "r")
    files = [tmp_path / n for n in "ab"]
    for f in files:
        f.write_text(f.name)
    good = registry.add(files[0], {"accuracy": 0.9})
    bad = registry.add(files[1], {"accuracy": 0.5})
    registry.promote(good, "accuracy")
    with pytest.raises(ValueError, match="worse"):
        registry.promote(bad, "accuracy")
    with pytest.raises(ValueError):
        registry.rollback()
    registry.promote(bad, "accuracy", tolerance=1.0)
    assert registry.rollback() == good == registry.production()
    registry.path(good).write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        registry.path(good)


def test_canary_and_drift() -> None:
    assert not in_canary("a", 0) and in_canary("a", 100)
    with pytest.raises(ValueError):
        in_canary("a", 101)
    x = np.random.default_rng(0).normal(size=1000)
    assert population_stability(x, x) == 0 and population_stability(x, x + 1) > 0.2
    with pytest.raises(ValueError):
        population_stability([], x)


def test_digit_reversal_undoes_itself() -> None:
    assert flip("12x+30=451") == "21x+03=154"
    assert flip(flip("12x+30=451")) == "12x+30=451"
