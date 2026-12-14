"""The HTTP API. Configured by environment variables; no secrets in the code.

ATLAS_CHUNKS         chunks.jsonl written by scripts/build_data.py
ATLAS_DB             SQLite file for attempts (default: in memory)
ATLAS_TEACHER_TOKEN  teacher views stay closed until this is set
ATLAS_OCR            trained photo-reader weights (optional)
ATLAS_WEB            built frontend folder (optional)

Student codes are not passwords: anyone who knows a code can add attempts to it.
"""

import io
import json
import os
import random
import secrets
import subprocess
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from atlas.agentic.patterns import stream
from atlas.checker import ocr
from atlas.checker.expr import parse
from atlas.checker.synthetic import SKILLS, working
from atlas.data.chunk import Chunk
from atlas.tutor.agent import Turn, respond
from atlas.tutor.memory import Memory, mastery_model
from atlas.tutor.retrieve import Index

MAX_IMAGE = 2_000_000
STUDENT = Field(pattern=r"^[a-z0-9]{4,16}$")


class Message(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class Work(BaseModel):
    student: str = STUDENT
    skill: str
    question: str = Field(max_length=100)
    lines: list[Annotated[str, Field(max_length=100)]] = Field(min_length=1, max_length=30)


class Speech(BaseModel):
    text: str = Field(min_length=1, max_length=500)


def speak(text: str) -> bytes:
    """WAV audio from espeak-ng. Text goes on stdin, never into the command line."""
    result = subprocess.run(
        ["espeak-ng", "--stdin", "--stdout", "-s", "150"],
        input=f"{text}\n".encode(),  # espeak drops a line with no newline
        capture_output=True,
        timeout=20,
        check=True,
    )
    return result.stdout


def create_app(
    chunks: list[Chunk],
    *,
    db: str = ":memory:",
    teacher_token: str | None = None,
    ocr_weights: Path | None = None,
    web: Path | None = None,
    rate_per_minute: int = 120,
) -> FastAPI:
    index = Index(chunks)
    memory = Memory(mastery_model(), db)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        memory.close()

    app = FastAPI(title="ATLAS", lifespan=lifespan)
    app.state.memory = memory
    cached = lru_cache(maxsize=512)(lambda m: respond(index, m))
    hits: defaultdict[str, deque[float]] = defaultdict(deque)
    stats = {"requests": 0, "errors": 0, "seconds": 0.0, "rate_limited": 0}
    reader = None
    if ocr_weights and ocr_weights.is_file():
        reader = ocr.network()
        reader.load_state_dict(torch.load(ocr_weights, weights_only=True))
        reader.eval()

    @app.middleware("http")
    async def limit_and_count(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        if request.url.path.startswith("/api"):
            recent = hits[request.client.host if request.client else "?"]
            while recent and recent[0] < start - 60:
                recent.popleft()
            if len(recent) >= rate_per_minute:
                stats["rate_limited"] += 1
                return JSONResponse({"detail": "Too many requests. Wait a minute."}, 429)
            recent.append(start)
        response = await call_next(request)
        stats["requests"] += 1
        stats["errors"] += response.status_code >= 500
        stats["seconds"] += time.perf_counter() - start
        return response

    @app.exception_handler(ValueError)
    async def bad_input(_: Request, error: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, 422)

    def teacher(x_teacher_token: Annotated[str, Header()] = "") -> None:
        if not teacher_token or not secrets.compare_digest(
            x_teacher_token.encode(), teacher_token.encode()
        ):
            raise HTTPException(401, "Enter the teacher token your school gave you.")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {"ok": True, "passages": len(chunks), "photo": reader is not None}

    @app.get("/metrics")
    def metrics() -> Response:
        text = "".join(f"atlas_{k}_total {v}\n" for k, v in stats.items())
        return Response(text, media_type="text/plain")

    @app.post("/api/ask")
    def ask(body: Message) -> Turn:
        return cached(body.message)

    @app.post("/api/ask/stream")
    def ask_stream(body: Message) -> StreamingResponse:
        return StreamingResponse(stream(cached(body.message).reply), media_type="text/event-stream")

    @app.post("/api/check")
    def check(body: Work) -> Turn:
        if body.skill not in SKILLS:
            raise HTTPException(422, "Unknown skill.")
        turn = respond(index, "\n".join([body.question, *body.lines]))
        if turn.marks and all(m["correct"] is not None for m in turn.marks):
            wrong = next((m for m in turn.marks if not m["correct"]), None)
            last = str(turn.marks[-1]["line"]).replace(" ", "")
            finished = not wrong and last.split("=")[0].isalpha()
            if wrong or finished:
                mistake = str(wrong["mistake"]) if wrong else None
                memory.record(body.student, body.skill, not wrong, mistake)
        return turn

    @app.get("/api/next/{student}")
    def next_question(student: str) -> dict[str, object]:
        skill = memory.next_skill(student)
        question = working(random.Random(), skill).question
        parse(question)
        return {"skill": skill, "question": question, "mastery": memory.mastery(student)}

    @app.get("/api/teacher", dependencies=[Depends(teacher)])
    def overview() -> list[dict[str, object]]:
        return memory.overview()

    @app.delete("/api/students/{student}", dependencies=[Depends(teacher)])
    def forget(student: str) -> dict[str, int]:
        return {"deleted": memory.forget(student)}

    @app.post("/api/photo")
    def photo(file: UploadFile) -> dict[str, list[str]]:
        if reader is None:
            raise HTTPException(503, "Photo reading is not set up. Type your working instead.")
        data = file.file.read(MAX_IMAGE + 1)
        if len(data) > MAX_IMAGE:
            raise HTTPException(413, "That picture is over 2 MB. Crop it and try again.")
        try:
            image = Image.open(io.BytesIO(data))
            if image.width * image.height > 4_000_000:
                raise HTTPException(413, "That picture is too large. Crop it and try again.")
            gray = 1 - np.asarray(image.convert("L"), dtype=np.float32) / 255
            lines = ocr.read(reader, gray.astype(np.float32))
        except (UnidentifiedImageError, OSError, IndexError) as error:
            raise HTTPException(422, "I could not read that file. Send a clear PNG.") from error
        return {"lines": lines}

    @app.post("/api/speak")
    def say(body: Speech) -> Response:
        try:
            return Response(speak(body.text), media_type="audio/wav")
        except (OSError, subprocess.SubprocessError) as error:
            raise HTTPException(503, "Reading aloud is not available here.") from error

    if web and web.is_dir():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app


def from_env() -> FastAPI:
    """uvicorn atlas.api.app:from_env --factory"""
    path = os.environ.get("ATLAS_CHUNKS", "")
    if not Path(path).is_file():
        raise RuntimeError("set ATLAS_CHUNKS to a chunks.jsonl; run scripts/build_data.py")
    chunks = [Chunk(**json.loads(line)) for line in Path(path).read_text().splitlines() if line]
    return create_app(
        chunks,
        db=os.environ.get("ATLAS_DB", ":memory:"),
        teacher_token=os.environ.get("ATLAS_TEACHER_TOKEN"),
        ocr_weights=Path(os.environ.get("ATLAS_OCR", "data/models/ocr.pt")),
        web=Path(os.environ.get("ATLAS_WEB", "frontend/dist")),
    )
