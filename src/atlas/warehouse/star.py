"""A small star schema in DuckDB, and a lake of versioned Parquet files under it."""

import json
import shutil
from pathlib import Path

import duckdb
import pandas as pd


def build_warehouse(frame: pd.DataFrame, path: str = ":memory:") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(path)
    con.register("log", frame)
    con.execute(
        """
        CREATE OR REPLACE TABLE dim_skill AS
            SELECT row_number() OVER (ORDER BY skill) AS skill_id, skill
            FROM (SELECT DISTINCT skill FROM log);
        CREATE OR REPLACE TABLE dim_student AS SELECT DISTINCT student FROM log;
        CREATE OR REPLACE TABLE fact_attempt AS
            SELECT log.student, skill_id, level, correct, seconds
            FROM log JOIN dim_skill USING (skill);
        """
    )
    con.unregister("log")
    return con


def weakest_skills(con: duckdb.DuckDBPyConnection) -> list[tuple[str, float]]:
    return con.execute(
        "SELECT skill, avg(correct) AS share FROM fact_attempt JOIN dim_skill USING (skill_id)"
        " GROUP BY skill ORDER BY share, skill"
    ).fetchall()


class Lake:
    """Append-only Parquet files plus numbered manifests: any old version can still be read."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def versions(self) -> list[int]:
        return sorted(int(p.stem) for p in self.root.glob("*.json"))

    def files(self, version: int | None = None) -> list[str]:
        known = self.versions()
        if not known:
            return []
        wanted = known[-1] if version is None else version
        if wanted not in known:
            raise ValueError(f"no version {wanted}")
        return list(json.loads((self.root / f"{wanted}.json").read_text()))

    def append(self, frame: pd.DataFrame) -> int:
        version = (self.versions() or [0])[-1] + 1
        folder = self.root / f"data-{version}"
        shutil.rmtree(folder, ignore_errors=True)  # left over from a write that never committed
        frame.to_parquet(folder, partition_cols=["skill"], index=False)
        new = sorted(str(p.relative_to(self.root)) for p in folder.rglob("*.parquet"))
        pending = self.root / f"{version}.pending"
        pending.write_text(json.dumps(self.files() + new))
        pending.rename(self.root / f"{version}.json")  # the commit: all or nothing
        return version

    def count(self, version: int | None = None) -> int:
        files = [str(self.root / f) for f in self.files(version)]
        if not files:
            return 0
        row = duckdb.execute("SELECT count(*) FROM read_parquet(?)", [files]).fetchone()
        assert row
        return int(row[0])
