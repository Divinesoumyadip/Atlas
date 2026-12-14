"""A small agent: pick a tool, act, look at the result, stop. Rules choose, not a model.

Tools only read the book and do exact algebra, so no input can make it take another action.
"""

import re
from dataclasses import asdict, dataclass, field

from atlas.checker.expr import Unsupported, parse
from atlas.checker.steps import check_working
from atlas.tutor.answer import answer
from atlas.tutor.retrieve import Index
from atlas.tutor.safety import SUPPORT, needs_support

MAX_STEPS = 4
LOOKUP = {
    "sign": "moving a term across the equals sign, sign error",
    "bracket": "expand brackets, multiply every term",
    "arithmetic": "check your answer in the original equation",
}


@dataclass
class Turn:
    reply: str
    trace: list[str] = field(default_factory=list)
    marks: list[dict[str, object]] = field(default_factory=list)
    citations: list[dict[str, object]] = field(default_factory=list)


def _cite(turn: Turn, index: Index, query: str) -> str:
    turn.trace.append(f"search_textbook: {query}")
    found = answer(index, query)
    turn.citations = [asdict(c) for c in found.citations]
    return found.text


def respond(index: Index, message: str) -> Turn:
    """One question, or a question on the first line and working on the lines below."""
    if len(message) > 2000:
        raise ValueError("that message is too long; send at most 2000 characters")
    if needs_support(message):
        return Turn(SUPPORT, ["safety: support message"])
    lines = [x.strip() for x in message.strip().splitlines() if x.strip()]
    if not lines:
        raise ValueError("type a question or your working first")
    turn = Turn("")
    try:
        parse(lines[0])
        is_equation = True
    except Unsupported as why:
        is_equation = False
        # Working we cannot read must not be answered with an unrelated quote from the book.
        looks_like_maths = "=" in lines[0] and (
            len(lines) > 1 or not re.search("[a-z]{2}", lines[0])
        )
        if looks_like_maths:
            return Turn(f"I can only check linear equations: {why}.", ["check_working: unreadable"])
    if not is_equation:
        turn.reply = _cite(turn, index, " ".join(lines)[:500])
    elif len(lines) == 1:
        # Give a way in, not the answer.
        turn.trace.append("hint: first step")
        turn.reply = "Try the first step yourself, then send your lines. " + _cite(
            turn, index, "which operation to undo first when solving an equation"
        )
    else:
        turn.trace.append("check_working")
        marks = check_working(lines[0], lines[1:])
        turn.marks = [asdict(m) for m in marks]
        wrong = next((m for m in marks if m.correct is False), None)
        if wrong:
            turn.reply = f"Look at '{wrong.line}'. {wrong.note}"
            if wrong.mistake in LOOKUP:  # quote the book only when the slip is recognised
                turn.reply += f" From your book: {_cite(turn, index, LOOKUP[wrong.mistake])}"
        elif any(m.correct is None for m in marks):
            turn.reply = "I could not check every line. See the notes beside them."
        else:
            done = parse(marks[-1].line)
            solved = done.letter and marks[-1].line.replace(" ", "").startswith(done.letter + "=")
            turn.reply = "Every line is right." + ("" if solved else " Keep going.")
    assert len(turn.trace) <= MAX_STEPS
    return turn
