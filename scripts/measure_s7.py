"""Section 7, agents. No large model is involved; policies are rules or learned tables."""

import asyncio
import json
import os
import random
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from mcp import Client

from atlas.agentic import coding, integrations, learning, loop, patterns, tools
from atlas.api.app import create_app
from atlas.checker.synthetic import working
from atlas.data.pipeline import build, write
from atlas.llm.prompting import Tool
from atlas.tutor.answer import answer
from atlas.tutor.memory import Memory, mastery_model
from atlas.tutor.retrieve import Index
from record import ROOT, record
from render_books import render_all

CHROMIUM = "/opt/pw-browsers/chromium-1243/chrome-linux64/chrome"


async def use_mcp(index: Index) -> list[str]:
    async with Client(integrations.mcp_server(index)) as client:
        listed = await client.list_tools()
        result = await client.call_tool("search_textbook", {"query": "what is an identity"})
        assert not result.is_error
        return [t.name for t in listed.tools]


def main() -> None:
    out: dict[str, object] = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        render_all(root)
        result = build(root)
        index = Index(result.chunks)
        search = tools.Registered(
            Tool("search", {"query": str}),
            "find a passage in the book",
            lambda query: answer(index, query).text,
        )
        add = tools.Registered(Tool("calculate", {"expression": str}), "do a sum", tools.sandbox)

        def policy(state: loop.State) -> str:
            """Plan two steps for 'topic | sum', then answer."""
            topic, total = state.goal.split("|")
            done = {s.tool for s in state.history}
            if "search" not in done:
                return json.dumps({"name": "search", "arguments": {"query": topic}})
            if "calculate" not in done:
                return json.dumps({"name": "calculate", "arguments": {"expression": total}})
            return json.dumps({"answer": state.history[-1].observation})

        goals = [f"what is an identity|{a}*{b}" for a in range(2, 12) for b in range(2, 7)]
        states = [loop.run(loop.State(g), policy, [search, add]) for g in goals]
        right = [
            float(s.answer or 0) == eval(g.split("|")[1])
            for s, g in zip(states, goals, strict=True)
        ]
        out["agent_suite"] = loop.trace_summary(states) | {
            "tasks_passed_share": float(np.mean(right))
        }

        planned = loop.run(
            loop.State("plan"),
            loop.planner(
                [("search", {"query": "what is an identity"}), ("calculate", {"expression": "6*7"})]
            ),
            [search, add],
        )
        out["planned_run_steps"] = len(planned.history)

        gated = tools.Registered(add.spec, add.description, tools.sandbox, needs_approval=True)
        refused = loop.run(loop.State("x|1+1"), policy, [search, gated], max_steps=3)
        out["without_approval_calculator_ran"] = any(
            s.tool == "calculate" and s.ok for s in refused.history
        )

        saved = root / "job.json"
        loop.run(
            loop.State("what is an identity|6*7"),
            policy,
            [search, add],
            max_steps=1,
            checkpoint=saved,
        )
        half = loop.State.load(saved)
        half.answer = None
        out["resumed_job_answer"] = loop.run(half, policy, [search, add]).answer

        out["patterns"] = {
            "route": patterns.route("2x=4", {"check": lambda m: "=" in m}, "search"),
            "chain": patterns.chain(" 2X = 4 ", [str.strip, str.lower]),
            "parallel_answers": len(
                patterns.parallel(lambda q: answer(index, q).text, ["identity"] * 8)
            ),
            "evaluator_attempts": patterns.evaluator_loop(str, lambda s: s == "3")[1],
            "orchestrated_sections": patterns.orchestrate(
                "identity;brackets",
                lambda t: t.split(";"),
                lambda q: answer(index, q).text,
                lambda parts: str(len(parts)),
            ),
            "stream_events": len(list(patterns.stream(answer(index, "what is an identity").text))),
        }

        failures = random.Random(0)

        def flaky(expression: str) -> float:
            if failures.random() < 0.3:
                raise TimeoutError("simulated time-out")
            return tools.sandbox(expression)

        for retries in (0, 2):
            failures.seed(0)
            unreliable = tools.Registered(add.spec, add.description, flaky)
            states = [
                loop.run(
                    loop.State(g),
                    policy,
                    [search, unreliable],
                    retries=retries,
                    breaker=loop.Breaker(100),
                )
                for g in goals
            ]
            out[f"share_passed_with_30pc_timeouts_retries_{retries}"] = float(
                np.mean(
                    [
                        s.answer == str(float(eval(g.split("|")[1])))
                        for s, g in zip(states, goals, strict=True)
                    ]
                )
            )

        questions = ["what is an identity", "how do I expand brackets"] * 50
        start = time.perf_counter()
        for q in questions:
            answer(index, q)
        cold = time.perf_counter() - start
        seen: dict[str, str] = {}
        start = time.perf_counter()
        for q in questions:
            if q not in seen:
                seen[q] = answer(index, q).text
        out["answer_cache"] = {"seconds_without": cold, "seconds_with": time.perf_counter() - start}

        out["coding_agent"] = coding.benchmark()
        out["mcp_tools_listed"] = asyncio.run(use_mcp(index))
        graph = integrations.graph(index)
        out["langgraph_reply"] = graph.invoke({"message": "2x=8\nx=5", "reply": ""})["reply"]
        out["api_operations_read_from_docs"] = len(
            tools.tools_from_openapi(create_app(result.chunks).openapi())
        )

        chooser = learning.HintChooser(["nudge", "example", "worked_step"], 0)
        truth = {"nudge": 0.4, "example": 0.55, "worked_step": 0.7}
        rng = np.random.default_rng(0)
        picks = []
        for _ in range(2000):
            style = chooser.choose()
            picks.append(style)
            chooser.feedback(style, bool(rng.random() < truth[style]))
        out["feedback_learning_share_best_style_last_500"] = picks[-500:].count("worked_step") / 500
        table = learning.q_route(learning.ToolEnv(0), 3000)
        out["learned_tool_routing"] = [learning.ToolEnv.TOOLS[i] for i in table.argmax(1)]

        rng2 = random.Random(1)
        work = [working(rng2, "both_sides", rng2.choice([None, "sign"])) for _ in range(100)]

        def careless(_: str) -> str:
            return "x=1"

        def careful(question: str) -> str:
            from atlas.checker.expr import parse

            return f"x={parse(question).solution()}"

        def judge(question: str, reply: str) -> float:
            from atlas.checker.steps import check_working

            return float(bool(check_working(question, [reply])[0].correct))

        out["debate_right_share"] = float(
            np.mean(
                [
                    judge(w.question, patterns.debate([careless, careful], judge, w.question))
                    for w in work
                ]
            )
        )
        out["careless_alone_right_share"] = float(np.mean([judge(w.question, "x=1") for w in work]))

        memory = Memory(mastery_model(), str(root / "m.db"))
        memory.record("abcd", "one_side", False, "sign")
        memory.close()
        again = Memory(mastery_model(), str(root / "m.db"))
        out["long_term_memory_survives_restart"] = bool(again.overview())
        again.close()

        folder = write(result, root / "data")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = os.environ | {
            "ATLAS_CHUNKS": str(folder / "chunks.jsonl"),
            "ATLAS_WEB": str(ROOT / "frontend" / "dist"),
        }
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "atlas.api.app:from_env",
                "--factory",
                "--port",
                str(port),
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                with socket.socket() as probe:
                    if probe.connect_ex(("127.0.0.1", port)) == 0:
                        break
                time.sleep(0.2)
            seen_text = integrations.browse_and_ask(
                f"http://127.0.0.1:{port}", "what is an identity", CHROMIUM
            )
            out["browser_agent_read_answer"] = (
                seen_text == answer(index, "what is an identity").text
            )
        finally:
            server.terminate()
            server.wait()
    record("s7", {"seed": 0}, out)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
