"""Postgres and pgvector. Every value is passed as a parameter, never formatted into SQL.

Search is exact (no approximate index): it is fast enough for a school's books.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import LiteralString

import psycopg

from atlas.data.chunk import Chunk
from atlas.data.embed import Lsa
from atlas.maths.linalg import Array

SCHEMA = (Path(__file__).parent / "schema.sql").read_text()


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    section: str
    section_title: str
    page_start: int
    text: str
    score: float


def _vector(values: Array) -> str:
    return "[" + ",".join(f"{v:.9g}" for v in values) + "]"


def load(conn: psycopg.Connection, version: str, chunks: list[Chunk], model: Lsa) -> bool:
    """Store one data version in a single transaction. False if it is already there."""
    if conn.info.parameter_status("server_encoding") != "UTF8":
        raise ValueError("the database must use UTF8, or text comes back as bytes")
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(SCHEMA)
        cur.execute(
            "INSERT INTO data_versions (version) VALUES (%s) ON CONFLICT DO NOTHING", [version]
        )
        if cur.rowcount == 0:
            return False
        cur.executemany(
            "INSERT INTO sections VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
            [
                (version, c.book, c.section, c.chapter, c.chapter_title, c.section_title)
                for c in chunks
            ],
        )
        rows = []
        for c in chunks:
            vector = model.embed(f"{c.section_title} {c.text}")
            if vector is None:
                raise ValueError(f"chunk {c.id} has no known words")
            where = (version, c.id, c.book, c.section, c.page_start, c.page_end)
            rows.append((*where, c.text, _vector(vector)))
        cur.executemany(
            "INSERT INTO chunks (version, id, book, section, page_start, page_end, text,"
            " embedding) VALUES (%s,%s,%s,%s,%s,%s,%s,%s::vector)",
            rows,
        )
    return True


SELECT: LiteralString = (
    "SELECT c.id, c.section, s.section_title, c.page_start, c.text, {score} AS score"
    " FROM chunks c JOIN sections s USING (version, book, section)"
)


def _check(query: str, k: int) -> None:
    if not query.strip() or len(query) > 500 or not 1 <= k <= 50:
        raise ValueError("query must be 1 to 500 characters and k between 1 and 50")


def keyword_search(conn: psycopg.Connection, version: str, query: str, k: int = 3) -> list[Hit]:
    """Full-text search that matches any of the query's words."""
    _check(query, k)
    sql = (
        "WITH q AS (SELECT replace(plainto_tsquery('english', %s)::text, '&', '|')::tsquery AS q) "
        + SELECT.replace("{score}", "ts_rank(c.search, q.q)")
        + " CROSS JOIN q WHERE c.version = %s AND c.search @@ q.q"
        + " ORDER BY score DESC, c.id LIMIT %s"
    )
    return [Hit(*row) for row in conn.execute(sql, [query, version, k]).fetchall()]


def vector_search(
    conn: psycopg.Connection, version: str, model: Lsa, query: str, k: int = 3
) -> list[Hit]:
    """Nearest passages by cosine similarity."""
    _check(query, k)
    embedded = model.embed(query)
    if embedded is None:
        return []
    vector = _vector(embedded)
    sql = (
        SELECT.replace("{score}", "1 - (c.embedding <=> %s::vector)")
        + " WHERE c.version = %s ORDER BY c.embedding <=> %s::vector, c.id LIMIT %s"
    )
    return [Hit(*row) for row in conn.execute(sql, [vector, version, vector, k]).fetchall()]


def chapter_summary(conn: psycopg.Connection, version: str) -> list[tuple[int, str, int, float]]:
    """Per section: chapter, section, passages, and its share of the chapter's text."""
    sql = """
        SELECT s.chapter, s.section, count(*)::int,
               (sum(length(c.text))
                / sum(sum(length(c.text))) OVER (PARTITION BY s.chapter))::float
        FROM chunks c JOIN sections s USING (version, book, section)
        WHERE c.version = %s
        GROUP BY s.chapter, s.section
        ORDER BY s.chapter, s.section
    """
    return conn.execute(sql, [version]).fetchall()
