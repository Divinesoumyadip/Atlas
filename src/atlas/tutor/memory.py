"""What each student has tried, how mastered each skill looks, and what to practise next.

Students are random codes, never names. Data can be deleted per student.
"""

import re
import sqlite3
import threading
from collections import Counter

import numpy as np

from atlas.checker.synthetic import SKILLS
from atlas.mastery.features import build_table, split_by_student
from atlas.mastery.models import Predict, fit_logistic
from atlas.mastery.simulate import Attempt, simulate

CODE = re.compile(r"[a-z0-9]{4,16}")
# The simulator's skills are statistically alike, so any three of its ids will do.
SKILL_ID = {"one_side": 1, "both_sides": 2, "brackets": 0}
ADVICE = {
    "sign": "Practise moving terms across: do the same to both sides, aloud.",
    "bracket": "Do three expansions, drawing an arrow to every term in the bracket.",
    "arithmetic": "Ask them to substitute each answer back into the question.",
    "other": "Work one example together and ask them to explain each line.",
}


def mastery_model() -> Predict:
    table = build_table(simulate(600, 0))
    train, valid, _ = split_by_student(table, 0)
    return fit_logistic(table, train, valid)


class Memory:
    def __init__(self, predict: Predict, path: str = ":memory:") -> None:
        self.predict = predict
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS attempts (id INTEGER PRIMARY KEY, student TEXT NOT NULL,"
            " skill TEXT NOT NULL, correct INTEGER NOT NULL, mistake TEXT)"
        )

    def close(self) -> None:
        self.db.close()

    @staticmethod
    def _code(student: str) -> str:
        if not CODE.fullmatch(student):
            raise ValueError("a student code is 4 to 16 lowercase letters or digits")
        return student

    def record(self, student: str, skill: str, correct: bool, mistake: str | None = None) -> None:
        if skill not in SKILLS:
            raise ValueError(f"unknown skill {skill}")
        with self.lock, self.db:
            self.db.execute(
                "INSERT INTO attempts (student, skill, correct, mistake) VALUES (?,?,?,?)",
                (self._code(student), skill, int(correct), mistake),
            )

    def _history(self, student: str) -> list[tuple[str, int, str | None]]:
        with self.lock:
            return self.db.execute(
                "SELECT skill, correct, mistake FROM attempts WHERE student = ? ORDER BY id",
                (self._code(student),),
            ).fetchall()

    def mastery(self, student: str) -> dict[str, float]:
        """Predicted chance of getting a medium question right on each skill."""
        past = [Attempt(0, SKILL_ID[s], 2, c, 0.0) for s, c, _ in self._history(student)]
        out = {}
        for skill in SKILLS:
            probe = Attempt(0, SKILL_ID[skill], 2, 0, 0.0)
            row = build_table([*past, probe]).x[-1:]
            out[skill] = float(self.predict(np.asarray(row))[0])
        return out

    def next_skill(self, student: str) -> str:
        """The weakest skill; among equals, the least practised."""
        mastery = self.mastery(student)
        tries = Counter(s for s, _, _ in self._history(student))
        return min(SKILLS, key=lambda s: (round(mastery[s], 2), tries[s]))

    def overview(self) -> list[dict[str, object]]:
        """For teachers: who is struggling, why, and a suggested next step. Weakest first."""
        with self.lock:
            students = [r[0] for r in self.db.execute("SELECT DISTINCT student FROM attempts")]
        rows = []
        for student in students:
            history = self._history(student)
            mastery = self.mastery(student)
            weakest = min(mastery, key=lambda s: mastery[s])
            mistakes = Counter(m for s, c, m in history if s == weakest and not c and m)
            main = mistakes.most_common(1)[0][0] if mistakes else None
            wrong = sum(1 for s, c, _ in history if s == weakest and not c)
            tries = sum(1 for s, _, _ in history if s == weakest)
            rows.append(
                {
                    "student": student,
                    "attempts": len(history),
                    "weakest_skill": weakest,
                    "mastery": round(mastery[weakest], 2),
                    "why": f"{wrong} of {tries} wrong"
                    + (f", mostly {main} mistakes" if main else ""),
                    "next_step": ADVICE[main] if main else "Set a few mixed questions.",
                }
            )
        return sorted(rows, key=lambda r: float(str(r["mastery"])))

    def forget(self, student: str) -> int:
        with self.lock, self.db:
            cursor = self.db.execute(
                "DELETE FROM attempts WHERE student = ?", (self._code(student),)
            )
        return cursor.rowcount
