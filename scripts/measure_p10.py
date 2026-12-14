"""P10: KV cache, batching, 8-bit and 4-bit weights, API latency and a profile."""

import json
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient

from atlas.api.app import create_app
from atlas.checker.synthetic import working
from atlas.data.pipeline import build
from atlas.llm.data import prompt, splits
from atlas.llm.fast import float_bytes, generate, quantise
from atlas.llm.train import complete, load, score
from measure_p4 import DATA_SEED, TEST, TRAIN
from record import ROOT, record
from render_books import render_all


def main() -> None:
    torch.set_num_threads(1)
    model, tok = load(ROOT / "data" / "models" / "with_steps-0.pt")
    items = splits(DATA_SEED, TRAIN, TEST)["test"]
    texts = [prompt(p) for p in items]
    longest = max(len(tok.encode(t)) for t in texts)
    same = [p for p in items if len(tok.encode(prompt(p))) == longest][:64]
    encoded = [tok.encode(prompt(p)) for p in same]

    def timed(run: object) -> tuple[float, list[str]]:
        start = time.perf_counter()
        out = run()  # type: ignore[operator]
        return time.perf_counter() - start, out

    plain, a = timed(lambda: complete(model, tok, [prompt(p) for p in same]))
    cached, b = timed(lambda: [tok.decode(generate(model, [e], 40)[0]) for e in encoded])
    batched, c = timed(lambda: [tok.decode(o) for o in generate(model, encoded, 40)])

    quantised = {}
    by_length: dict[int, list[int]] = {}
    for i, t in enumerate(texts):
        by_length.setdefault(len(tok.encode(t)), []).append(i)
    for bits in (8, 6, 4):
        small, size = quantise(model, bits)
        right = 0
        for group in by_length.values():
            for i, ids in zip(
                group, generate(small, [tok.encode(texts[i]) for i in group], 40), strict=True
            ):
                right += score(items[i], tok.decode(ids))["answer"]
        quantised[f"{bits}_bit"] = {"accuracy": right / len(items), "bytes": size}

    with tempfile.TemporaryDirectory() as tmp:
        render_all(Path(tmp))
        chunks = build(Path(tmp)).chunks
    client = TestClient(create_app(chunks, rate_per_minute=100_000))
    questions = [
        r.split("\t")[1]
        for r in (ROOT / "eval" / "retrieval_questions.tsv").read_text().splitlines()[1:]
    ]

    def one(i: int) -> tuple[str, float]:
        rng = random.Random(i)
        start = time.perf_counter()
        if i % 2:
            w = working(rng, "both_sides")
            response = client.post(
                "/api/check",
                json={
                    "student": "load",
                    "skill": w.skill,
                    "question": w.question,
                    "lines": w.lines,
                },
            )
            kind = "check"
        else:
            response = client.post("/api/ask", json={"message": rng.choice(questions)})
            kind = "ask"
        assert response.status_code == 200, response.text
        return kind, (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    with ThreadPoolExecutor(10) as pool:
        timings = list(pool.map(one, range(1000)))
    wall = time.perf_counter() - start
    latency = {
        kind: {
            f"p{q}_ms": float(np.percentile([t for k, t in timings if k == kind], q))
            for q in (50, 95, 99)
        }
        for kind in ("ask", "check")
    }
    with torch.profiler.profile() as profile:
        generate(model, encoded, 40)
    top = sorted(profile.key_averages(), key=lambda e: -e.self_cpu_time_total)[:5]
    metrics = {
        "generate_64_prompts_seconds": {
            "no_cache": plain,
            "kv_cache": cached,
            "kv_cache_batched": batched,
        },
        "cached_output_identical": a == b == c,
        "float32": {"bytes": float_bytes(model)},
        "quantised": quantised,
        "api_in_process_10_concurrent": latency | {"requests_per_second": 1000 / wall},
        "top_cpu_ops": {e.key: e.self_cpu_time_total / 1000 for e in top},
    }
    record("p10", {"threads": 1}, metrics)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
