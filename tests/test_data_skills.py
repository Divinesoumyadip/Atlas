import sqlite3
import subprocess
import sys
from pathlib import Path

import dagster as dg
import duckdb
import pytest
from openpyxl import load_workbook

from atlas.analytics import experiment, frames, report
from atlas.data import annotate, bench, curate
from atlas.tutor.memory import Memory, mastery_model
from atlas.warehouse import governance, orchestrate, spark_job, star, stream


def test_cleaning_and_outliers() -> None:
    raw = frames.messy_log(60, 0)
    log, counts = frames.clean(raw)
    assert log["seconds"].notna().all() and log["skill"].notna().all() and log.index.is_unique
    assert min(counts.values()) > 0
    flags = frames.flag_outliers(log["seconds"])
    assert (flags & log["planted_outlier"]).sum() / log["planted_outlier"].sum() > 0.9
    assert not frames.flag_outliers(log["seconds"] * 0 + 1).any()
    assert frames.explore(log)["rows"] == len(log)


def test_report_files(tmp_path: Path) -> None:
    log = frames.clean(frames.messy_log(5, 0))[0]
    assert report.charts(log, tmp_path / "c.png").stat().st_size > 5000
    book = load_workbook(report.spreadsheet(log, tmp_path / "s.xlsx"))
    assert book["Summary"]["B2"].value.startswith("=COUNTIF")
    assert book["Attempts"].max_row == len(log) + 1


def test_ab_testing() -> None:
    difference, p = experiment.two_proportions(50, 100, 70, 100)
    assert difference == pytest.approx(0.2) and p < 0.01
    assert experiment.two_proportions(0, 10, 0, 10)[1] == 1.0
    n = experiment.sample_size(0.6, 0.1)
    assert experiment.rejection_rate(0.6, 0.1, n, 500, 0) == pytest.approx(0.8, abs=0.07)
    with pytest.raises(ValueError):
        experiment.two_proportions(5, 1, 0, 1)
    with pytest.raises(ValueError):
        experiment.sample_size(0.5, 0)


def test_warehouse_lake_and_spark(tmp_path: Path) -> None:
    log = frames.clean(frames.messy_log(20, 0))[0]
    con = star.build_warehouse(log)
    shares = star.weakest_skills(con)
    assert len(shares) == 6 and shares[0][1] <= shares[-1][1]
    con.close()
    lake = star.Lake(tmp_path / "lake")
    assert lake.count() == 0
    named = log.assign(name=log["skill"])
    lake.append(named.iloc[:100])
    lake.append(named.iloc[100:])
    assert (lake.count(1), lake.count()) == (100, len(log))
    with pytest.raises(ValueError):
        lake.files(9)
    summary = spark_job.skill_summary([str(lake.root / f) for f in lake.files()])
    assert sum(n for n, _ in summary.values()) == len(log)


def test_stream_resumes_where_it_stopped(tmp_path: Path) -> None:
    log = stream.Log(tmp_path / "t", 2)
    for i in range(20):
        log.send(str(i % 4), {"skill": "one_side", "correct": i % 2})
    first = stream.Counts(log, tmp_path / "c.json")
    assert first.poll(limit=3) <= 6
    again = stream.Counts(log, tmp_path / "c.json")
    again.poll()
    assert again.total["one_side"] == 20 and again.right["one_side"] == 10
    with pytest.raises(ValueError):
        stream.Log(tmp_path, 0)


def test_dagster_runs_the_assets() -> None:
    run = dg.materialize(
        [*orchestrate.ASSETS, *orchestrate.CHECKS], instance=dg.DagsterInstance.ephemeral()
    )
    assert run.success and all(c.passed for c in run.get_asset_check_evaluations())


def test_governance() -> None:
    memory = Memory(mastery_model())
    for _ in range(5):
        memory.record("abcd", "one_side", True)
    assert governance.undeclared(memory.db) == []
    assert governance.keep_newest(memory.db, 2) == 3
    assert "student" not in governance.allowed_fields("analyst")
    with pytest.raises(ValueError):
        governance.keep_newest(sqlite3.Connection.__new__(sqlite3.Connection), -1)
    memory.close()


def test_curation_annotation_and_benchmark(tmp_path: Path) -> None:
    texts = ["solve 3x+2=14 for x", "Solve 3x+2=14 for  x", "what is a slope of a line"]
    assert curate.deduplicate(texts) == [0, 2]
    assert curate.contaminated(texts[:1], texts[1:]) == [0]
    assert annotate.kappa(["a", "b"], ["a", "b"]) == 1 and annotate.kappa(["a"], ["a"]) == 1
    with pytest.raises(ValueError):
        annotate.kappa([], [])
    queue = annotate.Queue(["x"])
    queue.submit("r1", 0, "a")
    assert queue.next_for("r1") is None and queue.next_for("r2") == 0
    queue.submit("r2", 0, "b")
    assert queue.disagreements() == [0]
    with pytest.raises(ValueError):
        queue.submit("r3", 0, "a")
    path = tmp_path / "b.jsonl"
    assert bench.write(bench.make(20, 1), path) == bench.write(bench.make(20, 1), path)
    assert 0 < bench.evaluate(path, lambda q, lines: [True] * len(lines)) < 1


def test_dbt_builds_and_tests_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = frames.clean(frames.messy_log(20, 0))[0]
    star.build_warehouse(log, str(tmp_path / "w.duckdb")).close()
    monkeypatch.setenv("ATLAS_DUCKDB", str(tmp_path / "w.duckdb"))
    project = str(Path(__file__).resolve().parents[1] / "dbt")
    command = [sys.executable, "-m", "dbt.cli.main", "--no-send-anonymous-usage-stats", "build",
               "--project-dir", project, "--profiles-dir", project,
               "--target-path", str(tmp_path / "t"), "--log-path", str(tmp_path / "l")]  # fmt: skip
    subprocess.run(command, check=True, capture_output=True)
    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    row = con.execute("SELECT sum(attempts) FROM skill_accuracy").fetchone()
    con.close()
    assert row and row[0] == len(log)
