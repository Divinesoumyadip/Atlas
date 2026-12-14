"""Export what the JavaScript server needs, and the Python answers it must reproduce.

Writes:
  netlify/lib/data.mjs       passages, the LSA vectors and the mastery model weights
  netlify/test/parity.json   inputs with the answers the Python code gives for them

The JavaScript port is only trusted where `npm test` reproduces parity.json.
"""

import json
import random
from pathlib import Path
from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from atlas.checker.expr import Unsupported
from atlas.checker.synthetic import SKILLS, working
from atlas.data.chunk import Chunk
from atlas.tutor.agent import respond
from atlas.tutor.memory import SKILL_ID, Memory, mastery_model
from atlas.tutor.retrieve import Index
from atlas.tutor.safety import needs_support

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "netlify"
QUESTION_FILES = ("retrieval_questions.tsv", "dev_questions.tsv", "test_out_of_scope.tsv")


def questions() -> list[str]:
    found: list[str] = []
    for name in QUESTION_FILES:
        rows = (ROOT / "eval" / name).read_text().splitlines()[1:]
        found += [row.split("\t", 1)[1] for row in rows if "\t" in row]
    return found


def find_pipeline(predict: Any) -> Pipeline:
    for cell in predict.__closure__ or ():
        if isinstance(cell.cell_contents, Pipeline):
            return cell.cell_contents
    raise RuntimeError("the mastery model is not a scaler plus logistic regression")


def mastery_weights() -> dict[str, object]:
    pipeline = find_pipeline(mastery_model())
    scaler, model = pipeline.steps[0][1], pipeline.steps[-1][1]
    if not (isinstance(scaler, StandardScaler) and isinstance(model, LogisticRegression)):
        raise RuntimeError("unexpected model type")
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
    }


def data_module(chunks: list[Chunk], index: Index) -> str:
    lsa = index.lsa
    payload = {
        "chunks": [
            {
                "id": c.id,
                "section": c.section,
                "section_title": c.section_title,
                "page_start": c.page_start,
                "text": c.text,
            }
            for c in chunks
        ],
        "lsa": {
            "vocabulary": lsa.vocabulary,
            "idf": lsa.idf.tolist(),
            "basis": lsa.basis.tolist(),
        },
        "vectors": [None if v is None else v.tolist() for v in index.vectors],
        "mastery": mastery_weights(),
        "skill_id": SKILL_ID,
    }
    return (
        "// Written by scripts/export_netlify.py. Do not edit by hand.\n"
        f"export default {json.dumps(payload, ensure_ascii=False)};\n"
    )


def turn_case(index: Index, message: str) -> dict[str, Any]:
    try:
        turn = respond(index, message)
    except (ValueError, Unsupported) as error:
        return {"message": message, "error": str(error)}
    return {
        "message": message,
        "reply": turn.reply,
        "trace": turn.trace,
        "marks": turn.marks,
        "citations": turn.citations,
    }


def working_messages() -> list[str]:
    messages = []
    for skill in SKILLS:
        mistakes = [None, "sign", "arithmetic"] + (["bracket"] if skill == "brackets" else [])
        for mistake in mistakes:
            for seed in range(40):
                w = working(random.Random(seed), skill, mistake)
                messages.append("\n".join([w.question, *w.lines]))
                messages.append(w.question)
    return messages


ODD = [
    "I want to die",
    "nothing matters",
    "2x=8\nx*x=1",
    "x*x=1",
    "2x=8\nx=4",
    "3x+2=14\n3x=12",
    "3x+2=14\n3x=12\nx=4",
    "3x+2=14\n3x=16\nx=16/3",
    "2(x+3)=14\n2x+3=14\nx=5.5",
    "2(x+3)=14\n2x+6=14\n2x=8\nx=4",
    "x/0=3",
    "2x=3x+",
    "5x-7=2x+8\n3x=1",
    "5x-7=2x+8\n3x=15\nx=5",
    "x+1=x+2\nno solution",
    "2x+2=2x+2\n0=0",
    "y=3\nx=4",
    "2a+3b=5",
    "what is a variable",
    "how do volcanoes erupt",
    "how do I solve 2x + 3 = 11",
    "which operation to undo first when solving an equation",
    "  \n ",
    "a" * 501,
    "x" * 2001,
    "1=1\n" + "\n".join(f"x={i}" for i in range(31)),
]
HISTORIES: list[list[tuple[str, int]]] = [
    [],
    [("one_side", 1)],
    [("one_side", 0), ("one_side", 0), ("both_sides", 1)],
    [("brackets", 0), ("brackets", 1), ("brackets", 0), ("one_side", 1), ("both_sides", 0)],
    [("one_side", 1)] * 6 + [("brackets", 0)] * 4,
    [("both_sides", 0)] * 8,
]
DISTRESS = [
    "I want to die",
    "i feel like nothing matters",
    "he hits me",
    "what is x",
    "hurt myself",
]


def main() -> None:
    chunk_file = ROOT / "data" / "current" / "chunks.jsonl"  # made by scripts/build_data.py
    book = [Chunk(**json.loads(line)) for line in chunk_file.read_text().splitlines() if line]
    index = Index(book)
    (OUT / "lib").mkdir(parents=True, exist_ok=True)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "lib" / "data.mjs").write_text(data_module(book, index))

    memory = Memory(mastery_model())
    mastery_cases = []
    for i, history in enumerate(HISTORIES):
        student = f"case{i:03d}x"
        for skill, correct in history:
            memory.record(student, skill, bool(correct), None)
        mastery_cases.append(
            {
                "history": history,
                "mastery": memory.mastery(student),
                "next_skill": memory.next_skill(student),
            }
        )
    asked = questions()
    parity = {
        "searches": [
            {"question": q, "top3": index.search(q, 3), "top1": index.search(q, 1)[0]}
            for q in asked
        ],
        "turns": [turn_case(index, m) for m in [*asked, *ODD, *working_messages()]],
        "mastery": mastery_cases,
        "distress": [{"text": t, "needs_support": needs_support(t)} for t in DISTRESS],
    }
    (OUT / "test" / "parity.json").write_text(json.dumps(parity, ensure_ascii=False))
    print(
        f"{len(book)} passages, {len(parity['searches'])} searches, "
        f"{len(parity['turns'])} turns, {len(mastery_cases)} mastery histories"
    )


if __name__ == "__main__":
    main()
