"""Section 2, data skills: each tool run once on simulated data, with what it found."""

import os
import tempfile
import time
from pathlib import Path

import dagster as dg
from dbt.cli.main import dbtRunner
from openpyxl import load_workbook

from atlas.analytics import experiment, frames, report
from atlas.checker.steps import check_working
from atlas.data import annotate, bench, curate
from atlas.llm.data import prompt, splits
from atlas.tutor.safety import needs_support
from atlas.warehouse import governance, orchestrate, spark_job, star, stream
from record import ROOT, record


def _private_instance() -> "dg.DagsterInstance":
    os.environ["DAGSTER_DISABLE_TELEMETRY"] = "1"
    return dg.DagsterInstance.ephemeral()  # type: ignore[no-untyped-call,unused-ignore]


def main() -> None:
    raw = frames.messy_log(500, 0)
    log, cleaned = frames.clean(raw)
    flags = frames.flag_outliers(log["seconds"])
    hit = flags & log["planted_outlier"]
    n = experiment.sample_size(0.6, 0.05)
    out: dict[str, object] = {
        "cleaning": cleaned,
        "outliers": {
            "precision": float(hit.sum() / flags.sum()),
            "recall": float(hit.sum() / log["planted_outlier"].sum()),
        },
        "eda": frames.explore(log),
        "ab_test": {
            "students_per_group_for_5_points": n,
            "false_positive_rate": experiment.rejection_rate(0.6, 0.0, n, 2000, 1),
            "power": experiment.rejection_rate(0.6, 0.05, n, 2000, 2),
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        small = log[log["student"] < 50]
        report.charts(log, ROOT / "docs" / "screens" / "class_report.png")
        sheet = report.spreadsheet(small, root / "class.xlsx")
        out["spreadsheet_rows"] = load_workbook(sheet)["Attempts"].max_row - 1

        con = star.build_warehouse(log, str(root / "w.duckdb"))
        out["warehouse_weakest"] = star.weakest_skills(con)[0]
        con.close()
        os.environ["ATLAS_DUCKDB"] = str(root / "w.duckdb")
        dbt_dir = str(ROOT / "dbt")
        built = dbtRunner().invoke(
            ["--no-send-anonymous-usage-stats", "build", "--project-dir", dbt_dir,
             "--profiles-dir", dbt_dir,
             "--target-path", str(root / "target"), "--log-path", str(root / "logs"), "--quiet"]
        )  # fmt: skip
        out["dbt"] = {
            "success": built.success,
            "models_and_tests": len(getattr(built.result, "results", [])),
        }

        lake = star.Lake(root / "lake")
        renamed = log.assign(name=log["skill"])
        lake.append(renamed.iloc[:1000])
        lake.append(renamed.iloc[1000:])
        out["lake"] = {"version_1_rows": lake.count(1), "latest_rows": lake.count()}
        start = time.perf_counter()
        spark = spark_job.skill_summary([str(lake.root / f) for f in lake.files()])
        out["spark"] = {
            "seconds_including_startup": time.perf_counter() - start,
            "rows": sum(n for n, _ in spark.values()),
        }

        topic = stream.Log(root / "topic")
        start = time.perf_counter()
        for row in log.head(5000).itertuples():
            topic.send(str(row.student), {"skill": row.skill, "correct": int(str(row.correct))})
        sent = time.perf_counter() - start
        consumer = stream.Counts(topic, root / "offsets.json")
        start = time.perf_counter()
        read = consumer.poll()
        out["stream"] = {
            "events": read,
            "sent_per_second": 5000 / sent,
            "read_per_second": read / (time.perf_counter() - start),
            "replayed_after_restart": stream.Counts(topic, root / "offsets.json").poll(),
        }

        run = dg.materialize(
            [*orchestrate.ASSETS, *orchestrate.CHECKS], instance=_private_instance()
        )
        out["dagster"] = {
            "success": run.success,
            "checks_passed": all(c.passed for c in run.get_asset_check_evaluations()),
        }

        data = splits(7, 2000, 200)
        texts = [prompt(p) for p in data["train"]]
        out["curation"] = {
            "documents": len(texts),
            "kept_after_near_dedup_at_0.8": len(curate.deduplicate(texts)),
            "test_items_found_in_training": len(
                curate.contaminated(texts, [prompt(p) for p in data["test"]])
            ),
        }

        # Two rule-based raters stand in for people; this shows the machinery, not rater quality.
        messages = ["I want to die", "i keep cutting myself", "this homework is killing me",
                    "nothing matters", "how do I expand brackets", "someone hits me"]  # fmt: skip
        queue = annotate.Queue(messages)
        rules = {"phrases": needs_support, "words": lambda t: "kill" in t or "die" in t}
        for name, rule in rules.items():
            while (i := queue.next_for(name)) is not None:
                queue.submit(name, i, "support" if rule(messages[i]) else "ordinary")  # type: ignore[no-untyped-call]
        labels = [[queue.labels[i][name] for i in range(len(messages))] for name in rules]
        out["annotation"] = {
            "kappa": annotate.kappa(*labels),
            "to_adjudicate": len(queue.disagreements()),
        }

        path = ROOT / "eval" / "atlas_bench.jsonl"
        digest = bench.write(bench.make(500, 2026), path)
        out["benchmark"] = {
            "cases": 500,
            "sha256_12": digest,
            "atlas_checker": bench.evaluate(
                path, lambda q, x: [bool(m.correct) for m in check_working(q, x)]
            ),
            "always_right_baseline": bench.evaluate(path, lambda q, x: [True] * len(x)),
        }

    db = __import__("sqlite3").connect(":memory:")
    db.execute("CREATE TABLE attempts (id INTEGER PRIMARY KEY, student, skill, correct, mistake)")
    db.executemany("INSERT INTO attempts (student) VALUES (?)", [(str(i % 5),) for i in range(100)])
    out["governance"] = {
        "undeclared_columns": governance.undeclared(db),
        "rows_removed_keeping_10_each": governance.keep_newest(db, 10),
        "analyst_fields": governance.allowed_fields("analyst"),
    }
    db.close()
    record("s2", {"seed": 0, "students": 500, "data": "simulated"}, out)
    print(out)


if __name__ == "__main__":
    main()
