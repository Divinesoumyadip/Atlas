import io
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from atlas.api.app import create_app, from_env
from atlas.checker import ocr
from atlas.data.chunk import Chunk
from atlas.data.pipeline import build, write
from atlas.tutor.agent import respond
from atlas.tutor.answer import REFUSAL, answer
from atlas.tutor.memory import Memory, mastery_model
from atlas.tutor.privacy import noisy_count
from atlas.tutor.retrieve import Index
from atlas.tutor.safety import SUPPORT


@pytest.fixture(scope="module")
def chunks(pdf_dir: Path) -> list[Chunk]:
    return build(pdf_dir).chunks


@pytest.fixture(scope="module")
def index(chunks: list[Chunk]) -> Index:
    return Index(chunks)


def test_every_quoted_sentence_is_in_its_cited_passage(index: Index) -> None:
    result = answer(index, "what is an identity")
    assert result.found and result.citations[0].section == "2.5"
    assert all(c.sentence in c.passage.replace("\n\n", " ") for c in result.citations)
    assert answer(index, "how do volcanoes erupt").text == REFUSAL
    with pytest.raises(ValueError):
        answer(index, " ")


def test_search_methods(index: Index) -> None:
    for method in ("bm25", "lsa", "hybrid", "rerank"):
        assert len(index.search("expand brackets", 3, method)) == 3
    with pytest.raises(ValueError):
        index.search("x", 3, "magic")
    with pytest.raises(ValueError):
        Index(index.chunks[:1])


def test_agent_chooses_tools(index: Index) -> None:
    assert respond(index, "I want to die").reply == SUPPORT
    assert respond(index, "what is an identity").citations
    assert "first step" in respond(index, "3x+2=14").reply
    wrong = respond(index, "5x-7=2x+8\n3x=1")
    assert wrong.marks[0]["correct"] is False and "From your book" in wrong.reply
    assert not respond(index, "2x=8\n7x=1").citations
    assert respond(index, "2x=8\nx=4").reply == "Every line is right."
    assert respond(index, "3x+2=14\n3x=12").reply.endswith("Keep going.")
    assert "could not check" in respond(index, "2x=8\nx*x=1").reply
    for unreadable in ("x*x=4", "2x+y=3\nx=1"):
        turn = respond(index, unreadable)
        assert "linear" in turn.reply and not turn.citations
    for bad in ("x" * 2001, "  "):
        with pytest.raises(ValueError):
            respond(index, bad)


def test_memory_picks_the_weak_skill_and_forgets() -> None:
    memory = Memory(mastery_model())
    for _ in range(5):
        memory.record("abcd", "one_side", True)
        memory.record("abcd", "both_sides", False, "sign")
    assert memory.next_skill("abcd") == "both_sides"
    row = memory.overview()[0]
    assert row["weakest_skill"] == "both_sides" and "sign" in str(row["why"])
    assert memory.forget("abcd") == 10 and memory.overview() == []
    for bad in (("NO", "one_side"), ("abcd", "nope")):
        with pytest.raises(ValueError):
            memory.record(*bad, True)
    memory.close()


@pytest.fixture
def app_for() -> Iterator[Callable[..., TestClient]]:
    made: list[TestClient] = []

    def make(*args: object, **kwargs: object) -> TestClient:
        made.append(TestClient(create_app(*args, **kwargs)))  # type: ignore[arg-type]
        return made[-1]

    yield make
    for client in made:
        client.app.state.memory.close()  # type: ignore[attr-defined]


def test_api(chunks: list[Chunk], tmp_path: Path, app_for: Callable[..., TestClient]) -> None:
    weights = tmp_path / "ocr.pt"
    torch.save(ocr.network().state_dict(), weights)
    (tmp_path / "index.html").write_text("<p>web</p>")
    client = TestClient(
        create_app(chunks, teacher_token="t0ken", ocr_weights=weights, web=tmp_path)
    )
    assert client.get("/health").json()["photo"] is True
    assert client.get("/").text == "<p>web</p>"
    assert client.post("/api/ask", json={"message": "what is an identity"}).json()["citations"]
    work = {"student": "abcd", "skill": "one_side", "question": "2x=8", "lines": ["x=5"]}
    assert client.post("/api/check", json=work).json()["marks"][0]["correct"] is False
    assert client.post("/api/check", json=work | {"skill": "nope"}).status_code == 422
    unreadable = client.post("/api/check", json=work | {"question": "x*x=1"}).json()
    assert unreadable["marks"] == [] and unreadable["reply"]
    assert "=" in client.get("/api/next/abcd").json()["question"]
    assert client.get("/api/next/NOPE!").status_code == 422
    assert client.get("/api/teacher").status_code == 401
    header = {"X-Teacher-Token": "t0ken"}
    assert client.get("/api/teacher", headers=header).json()[0]["student"] == "abcd"
    assert client.delete("/api/students/abcd", headers=header).json() == {"deleted": 1}
    png = io.BytesIO()
    Image.fromarray(((1 - ocr.render(["x=4"], "DejaVuSans")) * 255).astype(np.uint8)).save(
        png, "PNG"
    )
    assert "lines" in client.post("/api/photo", files={"file": png.getvalue()}).json()
    assert client.post("/api/photo", files={"file": b"not a picture"}).status_code == 422
    assert client.post("/api/photo", files={"file": b"0" * 2_000_001}).status_code == 413
    huge = io.BytesIO()
    Image.new("L", (3000, 3000)).save(huge, "PNG")
    assert client.post("/api/photo", files={"file": huge.getvalue()}).status_code == 413
    speech = client.post("/api/speak", json={"text": "x is four"})
    assert speech.status_code == 200 and len(speech.content) > 5000  # not silence
    assert "atlas_requests_total" in client.get("/metrics").text


def test_limits(
    chunks: list[Chunk], monkeypatch: pytest.MonkeyPatch, app_for: Callable[..., TestClient]
) -> None:
    client = app_for(chunks, rate_per_minute=2)
    codes = [client.post("/api/ask", json={"message": "identity"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert client.post("/api/photo", files={"file": b"x"}).status_code == 429
    open_client = app_for(chunks)
    assert open_client.post("/api/photo", files={"file": b"x"}).status_code == 503
    assert open_client.get("/api/teacher", headers={"X-Teacher-Token": ""}).status_code == 401
    monkeypatch.setattr(
        "atlas.api.app.subprocess.run", lambda *a, **k: (_ for _ in ()).throw(OSError())
    )
    assert open_client.post("/api/speak", json={"text": "hi"}).status_code == 503


def test_app_from_environment(
    pdf_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ATLAS_CHUNKS", raising=False)
    with pytest.raises(RuntimeError):
        from_env()
    folder = write(build(pdf_dir), tmp_path)
    monkeypatch.setenv("ATLAS_CHUNKS", str(folder / "chunks.jsonl"))
    with TestClient(from_env()) as client:  # leaving the block runs shutdown
        assert client.get("/health").json()["passages"] == 25


def test_private_counts() -> None:
    rng = np.random.default_rng(0)
    assert np.mean([noisy_count(10, 1.0, rng) for _ in range(5000)]) == pytest.approx(10, abs=0.1)
    with pytest.raises(ValueError):
        noisy_count(1, 0, rng)
