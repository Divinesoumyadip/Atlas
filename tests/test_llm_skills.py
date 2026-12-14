import json

import pytest
import torch

from atlas.llm import decoding, variants, verify
from atlas.llm.bpe import Tokenizer
from atlas.llm.data import problems, prompt, solution
from atlas.llm.lora import trainable
from atlas.llm.model import GPT, Config
from atlas.llm.prompting import Message, Tool, few_shot, parse_call, render
from atlas.llm.train import complete

PROBLEM = (3, 2, 1, 10)


@pytest.fixture(scope="module")
def small() -> tuple[GPT, Tokenizer]:
    texts = [prompt(p) + solution(p, True) for p in problems(60, 0)]
    tok = Tokenizer.train(texts, 5)
    torch.manual_seed(0)
    return GPT(Config(vocab=tok.size, context=48, layers=1, heads=2, width=32)).eval(), tok


def test_prompts_and_tools() -> None:
    chat = [Message("system", "Give only the answer."), Message("user", "2x=4")]
    assert render(chat) == "==2x=4\n" and render(chat[1:]) == "++2x=4\n"
    for bad in ([], [Message("system", "Be a pirate."), chat[1]]):
        with pytest.raises(ValueError):
            render(bad)
    with pytest.raises(ValueError):
        Message("robot", "x")
    assert few_shot([PROBLEM], PROBLEM).count("3x+2=x+10") == 2
    tool = Tool("find", {"query": str})
    assert tool.schema()["parameters"]["properties"]["query"] == {"type": "string"}
    assert parse_call('{"name":"find","arguments":{"query":"a"}}', [tool]) == (
        "find",
        {"query": "a"},
    )
    for text in ("x", "{}", '{"name":"no","arguments":{}}', '{"name":"find","arguments":{}}',
                 '{"name":"find","arguments":{"query":1}}'):  # fmt: skip
        with pytest.raises(ValueError):
            parse_call(text, [tool])


def test_forced_json_and_sampling(small: tuple[GPT, Tokenizer]) -> None:
    model, tok = small
    reply = json.loads(decoding.answer_json(model, tok, prompt(PROBLEM)))
    assert isinstance(reply["x"], int)
    assert len(decoding.sample_many(model, tok, prompt(PROBLEM), 3, 1.0, 0)) == 3


def test_speculative_matches_greedy(small: tuple[GPT, Tokenizer]) -> None:
    model, tok = small
    torch.manual_seed(5)
    other = GPT(model.config).eval()
    wanted = complete(model, tok, [prompt(PROBLEM)])[0]
    for draft in (model, other):
        got, calls = decoding.speculative(model, draft, tok.encode(prompt(PROBLEM)), 48)
        assert tok.decode(got) == wanted and calls >= 1
    assert decoding.speculative(model, model, tok.encode(prompt(PROBLEM)), 48)[1] < 48


def test_verifier_and_search() -> None:
    good = solution(PROBLEM, True)
    assert verify.solves(PROBLEM, good) and verify.process_reward(PROBLEM, good) == 1
    assert not verify.solves(PROBLEM, "x=9") and not verify.solves(PROBLEM, "hello")
    assert verify.process_reward(PROBLEM, "x*x=1") == 0
    assert verify.choose(PROBLEM, ["x=9", good, "2x=8\nx=1"]) == good
    with pytest.raises(ValueError):
        verify.choose(PROBLEM, [])


def test_variants(small: tuple[GPT, Tokenizer]) -> None:
    model, _ = small
    ids = torch.arange(1, 9)[None]
    experts = variants.with_experts(model, 3)
    assert experts(ids).shape == model(ids).shape
    narrow = variants.with_window(model, 1)
    other = ids.clone()
    other[0, 0] = 5
    torch.testing.assert_close(narrow(ids)[0, -1], narrow(other)[0, -1])
    torch.testing.assert_close(variants.with_window(model, 48)(ids), model(ids))
    with pytest.raises(ValueError):
        variants.with_window(model, 0)
    logits = model(ids)
    targets = ids.clone()
    same = variants.distil_loss(logits, logits, targets, mix=1.0)
    assert same.item() == pytest.approx(0, abs=1e-5)
    assert trainable(variants.qlora(model)) < trainable(model)
    logp = torch.zeros(2, requires_grad=True)
    variants.policy_gradient_loss(logp, torch.tensor([1.0, 0.0]), torch.zeros(2)).backward()
    assert logp.grad is not None and logp.grad[0] < 0 < logp.grad[1]
    assert variants.training_cost(10, 10, 600, 3600)["cost"] == pytest.approx(1)
    with pytest.raises(ValueError):
        variants.training_cost(0, 1, 1, 1)
    solver = variants.ImageSolver(model, pixels=20, slots=4)
    assert solver(torch.zeros(2, 20), ids.repeat(2, 1)).shape == (2, 8, model.config.vocab)


def test_chat_api_and_reward_model() -> None:
    import torch
    from fastapi.testclient import TestClient

    from atlas.llm.bpe import Tokenizer
    from atlas.llm.chat import ask, chat_app
    from atlas.llm.model import GPT, Config
    from atlas.llm.reward import features, fit_reward, pair_accuracy, power_law

    torch.manual_seed(0)
    tok = Tokenizer.train("2x+3=11\nx=4\n++==" * 3, 30)
    model = GPT(Config(vocab=tok.size, context=32, layers=1, heads=2, width=16))
    with TestClient(chat_app(model, tok)) as client:
        assert isinstance(ask(client, "2x+3=11", "Show every step."), str)
        long = {"messages": [{"role": "user", "content": "x" * 100}]}
        assert client.post("/v1/chat/completions", json=long).status_code == 422
        assert client.post("/v1/chat/completions", json={"messages": []}).status_code == 422
    good = torch.randn(64, 16) + 1
    bad = torch.randn(64, 16) - 1
    assert pair_accuracy(fit_reward(good, bad, steps=50), good, bad) > 0.9
    assert features(model, torch.tensor([[1, 2, 0]])).shape == (1, 16)
    assert abs(power_law([1, 10, 100], [1, 0.1, 0.01])[1] - 1) < 1e-6
    with pytest.raises(ValueError):
        power_law([1], [1])
