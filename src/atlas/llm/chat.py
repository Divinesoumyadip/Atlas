"""An OpenAI-style chat endpoint for the small local model, and a client for it.

Pass an httpx.Client with a timeout when calling a running server.
"""

from typing import Any, Literal, Protocol

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from atlas.llm.bpe import Tokenizer
from atlas.llm.model import GPT
from atlas.llm.prompting import Message, render
from atlas.llm.train import complete


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=200)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=10)


def chat_app(model: GPT, tokenizer: Tokenizer) -> FastAPI:
    app = FastAPI(title="ATLAS chat")

    @app.post("/v1/chat/completions")
    def completions(body: ChatRequest) -> dict[str, object]:
        try:
            messages = [Message(m.role, m.content) for m in body.messages]
            text = render(messages)
            if not any(m.role == "system" for m in messages):
                # No instruction marker: models that were never instruction-tuned need plain text.
                text = [m.content for m in messages if m.role == "user"][-1].strip() + "\n"
            if len(tokenizer.encode(text)) >= model.config.context:
                raise ValueError("the message is too long for this model")
            reply = complete(model, tokenizer, [text])[0]
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        message = {"role": "assistant", "content": reply}
        return {"object": "chat.completion", "choices": [{"index": 0, "message": message}]}

    return app


class Poster(Protocol):
    def post(self, url: str, *, json: Any) -> Any: ...


def ask(client: Poster, question: str, system: str | None = None) -> str:
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": question})
    response = client.post("/v1/chat/completions", json={"messages": messages})
    response.raise_for_status()
    return str(response.json()["choices"][0]["message"]["content"])
