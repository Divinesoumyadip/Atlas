"""The same skill summary as a Spark job (local mode, two cores). Needs Java."""

from typing import Any

from pyspark.sql import SparkSession
from pyspark.sql import functions as fn


def skill_summary(parquet_files: list[str]) -> dict[str, tuple[int, float]]:
    spark: Any = (
        SparkSession.builder.master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .getOrCreate()
    )
    try:
        rows = (
            spark.read.parquet(*parquet_files)
            .groupBy("name")
            .agg(fn.count("*").alias("n"), fn.avg("correct").alias("share"))
            .collect()
        )
        return {r["name"]: (r["n"], r["share"]) for r in rows}
    finally:
        spark.stop()
