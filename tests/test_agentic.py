import asyncio
import json
from pathlib import Path

import numpy as np
import pytest
from mcp import Client

from atlas.agentic import coding, integrations, learning, loop, patterns, tools
from atlas.data.pipeline import build
from atlas.llm.prompting import Tool
from atlas.tutor.retrieve import Index


@pytest.fixture(scope="module")
def index(pdf_dir: Path) -> Index:
    return Index(build(pdf_dir).chunks)


def test_sandbox_only_does_sums() -> None:
    assert tools.sandbox("(2+3)*4/5-1") == 3
    for bad in ("__import__('os')", "9**9**9", "'a'", "1;2", "x+1", "1" * 201, "1/0"):
        with pytest.raises(ValueError):
            tools.sandbox(bad)


def test_descriptions_from_docs() -> None:
    doc = {"paths": {"/a": {"get": {"summary": "read"}}}}
    assert tools.tools_from_openapi(doc) == [{"method": "GET", "path": "/a", "summary": "read"}]
    made = tools.Registered(Tool("f", {"x": str}), "does f", str)
    assert tools.describe([made]) == "- f(x): does f"


def call(name: str, **arguments: object) -> str:
    return json.dumps({"name": name, "arguments": arguments})


def test_loop_limits_approval_retries_and_checkpoints(tmp_path: Path) -> None:
    calls = []

    def fails_once(x: str) -> str:
        calls.append(x)
        if len(calls) == 1:
            raise TimeoutError("slow")
        return x

    registry = [
        tools.Registered(Tool("echo", {"x": str}), "", fails_once),
        tools.Registered(Tool("delete", {}), "", lambda: "gone", needs_approval=True),
    ]
    script = iter([call("echo", x="a"), "rubbish", call("delete"), '{"answer": "ok"}'])
    path = tmp_path / "run.json"
    state = loop.run(loop.State("g"), lambda s: next(script), registry, checkpoint=path)
    assert state.answer == "ok" and [s.ok for s in state.history] == [True, False, False]
    assert len(calls) == 2 and loop.State.load(path) == state
    endless = loop.run(loop.State("g"), lambda s: call("delete"), registry, max_steps=2,
                       approve=lambda n, a: True)  # fmt: skip
    assert len(endless.history) == 2 and "limit" in str(endless.answer)

    def broken(x: str) -> str:
        raise ValueError("no")

    bad = [tools.Registered(Tool("echo", {"x": str}), "", broken)]
    state = loop.run(loop.State("g"), lambda s: call("echo", x="a"), bad, max_steps=4,
                     breaker=loop.Breaker(2))  # fmt: skip
    assert "switched off" in state.history[-1].observation
    assert loop.trace_summary([state])["failed_step_share"] == 1


def test_patterns() -> None:
    assert patterns.route("2x=4", {"maths": lambda m: "=" in m}, "chat") == "maths"
    assert patterns.route("hi", {}, "chat") == "chat"
    assert patterns.chain(2, [lambda v: v + 1, lambda v: v * 3]) == 9
    assert patterns.evaluator_loop(str, lambda s: s == "2") == ("2", 3)
    assert patterns.orchestrate("a b", str.split, str.upper, "+".join) == "A+B"
    assert patterns.debate([lambda q: "1", lambda q: "22"], lambda q, a: len(a), "q") == "22"
    assert list(patterns.stream("a b"))[-1].startswith("event: done")
    with pytest.raises(ValueError):
        patterns.evaluator_loop(str, bool, 0)
    with pytest.raises(ValueError):
        patterns.debate([], lambda q, a: 0, "q")


def test_coding_agent_repairs_injected_bugs() -> None:
    assert coding.passes(coding.SOURCE)
    out = coding.benchmark()
    assert out["bugs"] > 5 and out["fixed_share"] == 1
    assert coding.repair("def solve(a):\n    return a", 5) == (None, 0)
    assert coding.repair(coding.SOURCE.replace("a - c", "a + c"), 0)[0] is None


def test_learning() -> None:
    chooser = learning.HintChooser(["a", "b"])
    for _ in range(300):
        style = chooser.choose()
        chooser.feedback(style, style == "b")
    assert [chooser.choose() for _ in range(20)].count("b") > 15
    with pytest.raises(ValueError):
        learning.HintChooser([])
    assert np.array_equal(learning.q_route(learning.ToolEnv(0), 2000).argmax(1), [0, 1, 2])


def test_mcp_and_langgraph(index: Index) -> None:
    async def go() -> tuple[list[str], bool]:
        async with Client(integrations.mcp_server(index)) as client:
            listed = await client.list_tools()
            result = await client.call_tool("check_steps", {"question": "2x=4", "lines": ["x=2"]})
            return [t.name for t in listed.tools], bool(result.is_error)

    assert asyncio.run(go()) == (["search_textbook", "check_steps"], False)
    graph = integrations.graph(index)
    assert "x=5" in graph.invoke({"message": "2x=8\nx=5", "reply": ""})["reply"]
    assert graph.invoke({"message": "2x=8\nx=4", "reply": ""})["reply"] == "Every line is right."
    assert graph.invoke({"message": "what is an identity", "reply": ""})["reply"]


def test_browser_agent_refuses_other_sites() -> None:
    with pytest.raises(ValueError):
        integrations.browse_and_ask("https://example.com", "q", "/nowhere")


def test_streaming_endpoint(index: Index) -> None:
    from fastapi.testclient import TestClient

    from atlas.api.app import create_app

    with TestClient(create_app(index.chunks)) as client:
        reply = client.post("/api/ask/stream", json={"message": "what is an identity"})
        assert reply.text.startswith("data: ") and "event: done" in reply.text


def test_planner_works_through_its_list() -> None:
    echo = [tools.Registered(Tool("echo", {"x": str}), "", lambda x: x)]
    state = loop.run(
        loop.State("g"), loop.planner([("echo", {"x": "a"}), ("echo", {"x": "b"})]), echo
    )
    assert state.answer == "b" and state.plan == [] and len(state.history) == 2
