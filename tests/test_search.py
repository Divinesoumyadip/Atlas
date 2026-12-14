import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import psycopg
import pytest

from atlas.data import store
from atlas.data.embed import Lsa
from atlas.data.pipeline import Build, build

DSN = os.environ.get("ATLAS_DSN")
needs_db = pytest.mark.skipif(not DSN, reason="set ATLAS_DSN to run database tests")


@pytest.fixture(scope="module")
def built(pdf_dir: Path) -> Build:
    return build(pdf_dir)


@pytest.fixture(scope="module")
def model(built: Build) -> Lsa:
    return Lsa.fit([c.text for c in built.chunks])


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    assert DSN
    # Everything, including the schema, is rolled back after each test.
    with (
        psycopg.connect(DSN, autocommit=True) as connection,
        connection.transaction(force_rollback=True),
    ):
        connection.execute("CREATE SCHEMA atlas_test")
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute("SET LOCAL search_path TO atlas_test, public")
        yield connection


def test_embeddings_are_unit_vectors(model: Lsa) -> None:
    vector = model.embed("reverse the inequality sign")
    assert vector is not None
    assert np.linalg.norm(vector) == pytest.approx(1)
    assert model.embed("zebra") is None
    with pytest.raises(ValueError):
        Lsa.fit(["only one"])


@needs_db
def test_load_once_then_search(conn: psycopg.Connection, built: Build, model: Lsa) -> None:
    assert store.load(conn, built.version, built.chunks, model)
    assert not store.load(conn, built.version, built.chunks, model)
    for hits in (
        store.keyword_search(conn, built.version, "what is an identity"),
        store.vector_search(conn, built.version, model, "what is an identity"),
    ):
        assert hits[0].section == "2.5"
        assert isinstance(hits[0].text, str) and hits[0].page_start >= 1
    assert store.vector_search(conn, built.version, model, "zebra") == []
    summary = store.chapter_summary(conn, built.version)
    assert sum(share for chapter, _, _, share in summary if chapter == 1) == pytest.approx(1)


@needs_db
def test_search_treats_input_as_data(conn: psycopg.Connection, built: Build, model: Lsa) -> None:
    store.load(conn, built.version, built.chunks, model)
    store.keyword_search(conn, built.version, "'; DROP TABLE chunks; -- & | !")
    assert conn.execute("SELECT count(*) FROM chunks").fetchone() == (len(built.chunks),)
    for query, k in ((" ", 3), ("x" * 501, 3), ("x", 0)):
        with pytest.raises(ValueError):
            store.keyword_search(conn, built.version, query, k)


@needs_db
def test_bad_chunk_loads_nothing(conn: psycopg.Connection, built: Build) -> None:
    unrelated = Lsa.fit(["zebra", "yak"])
    with pytest.raises(ValueError, match="no known words"):
        store.load(conn, built.version, built.chunks, unrelated)
    assert conn.execute("SELECT to_regclass('atlas_test.data_versions')").fetchone() == (None,)


def test_non_utf8_database_is_refused(built: Build, model: Lsa) -> None:
    class Info:
        def parameter_status(self, name: str) -> str:
            return "SQL_ASCII"

    class Conn:
        info = Info()

    with pytest.raises(ValueError, match="UTF8"):
        store.load(Conn(), built.version, built.chunks, model)  # type: ignore[arg-type]
