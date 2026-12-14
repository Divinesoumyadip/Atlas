"""What each stored field is, who may read it, and when it is removed."""

import sqlite3

# field: (class, roles that may read it)
CATALOGUE = {
    "student": ("pseudonym", {"teacher"}),
    "skill": ("learning record", {"teacher", "analyst"}),
    "correct": ("learning record", {"teacher", "analyst"}),
    "mistake": ("learning record", {"teacher"}),
    "id": ("internal", {"teacher", "analyst"}),
}


def allowed_fields(role: str) -> list[str]:
    return [name for name, (_, roles) in CATALOGUE.items() if role in roles]


def undeclared(db: sqlite3.Connection, table: str = "attempts") -> list[str]:
    """Columns that exist but are not in the catalogue. Should always be empty."""
    columns = [r[0] for r in db.execute("SELECT name FROM pragma_table_info(?)", (table,))]
    return [c for c in columns if c not in CATALOGUE]


def keep_newest(db: sqlite3.Connection, per_student: int) -> int:
    """Retention: delete all but each student's newest rows. Returns how many went."""
    if per_student < 0:
        raise ValueError("cannot keep a negative number of rows")
    with db:
        return db.execute(
            "DELETE FROM attempts WHERE id IN (SELECT id FROM (SELECT id, row_number() OVER"
            " (PARTITION BY student ORDER BY id DESC) AS age FROM attempts) WHERE age > ?)",
            (per_student,),
        ).rowcount
