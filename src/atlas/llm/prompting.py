"""Chat messages, system prompts, few-shot examples and tool calls for a local model."""

import json
from dataclasses import dataclass
from typing import Any

from atlas.llm.data import Problem, prompt, solution

ROLES = ("system", "user", "assistant")
# The system message picks how to answer. The tiny model only knows algebra characters, so each
# instruction becomes a marker that never occurs in an equation.
STYLES = {"Show every step.": "++", "Give only the answer.": "=="}


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}")


def render(messages: list[Message]) -> str:
    """The text the model actually sees: an instruction marker, then the last question."""
    system = [m.content for m in messages if m.role == "system"]
    users = [m.content for m in messages if m.role == "user"]
    if not users:
        raise ValueError("there is no user message")
    if system and system[0] not in STYLES:
        raise ValueError(f"this model knows these system prompts: {sorted(STYLES)}")
    return STYLES[system[0] if system else "Show every step."] + users[-1].strip() + "\n"


def few_shot(examples: list[Problem], question: Problem, steps: bool = True) -> str:
    """Solved examples before the question, as one would do with a large model."""
    return "".join(prompt(p) + solution(p, steps) for p in examples) + prompt(question)


@dataclass(frozen=True)
class Tool:
    name: str
    parameters: dict[str, type]

    def schema(self) -> dict[str, Any]:
        names = {str: "string", int: "integer", float: "number", bool: "boolean"}
        return {
            "name": self.name,
            "parameters": {
                "type": "object",
                "required": list(self.parameters),
                "properties": {k: {"type": names[v]} for k, v in self.parameters.items()},
            },
        }


def parse_call(text: str, tools: list[Tool]) -> tuple[str, dict[str, Any]]:
    """Accept a model's JSON tool call only if the tool exists and every argument fits."""
    try:
        call = json.loads(text)
        name, arguments = call["name"], call["arguments"]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError("not a tool call: expected {name, arguments}") from error
    tool = next((t for t in tools if t.name == name), None)
    if tool is None:
        raise ValueError(f"no tool called {name}")
    if not isinstance(arguments, dict) or set(arguments) != set(tool.parameters):
        raise ValueError(f"{name} needs exactly {sorted(tool.parameters)}")
    for key, kind in tool.parameters.items():
        if type(arguments[key]) is not kind:
            raise ValueError(f"{key} must be {kind.__name__}")
    return name, arguments
