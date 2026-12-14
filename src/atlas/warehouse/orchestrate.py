"""The data steps as Dagster assets, so order, retries and lineage are the tool's job."""

import dagster as dg
import pandas as pd

from atlas.analytics.frames import clean, explore, messy_log


@dg.asset
def raw_attempts() -> pd.DataFrame:
    return messy_log(100, 0)


@dg.asset(retry_policy=dg.RetryPolicy(max_retries=2))
def clean_attempts(raw_attempts: pd.DataFrame) -> pd.DataFrame:
    return clean(raw_attempts)[0]


@dg.asset
def summary(clean_attempts: pd.DataFrame) -> dict[str, object]:
    return explore(clean_attempts)


@dg.asset_check(asset=clean_attempts)
def no_missing(clean_attempts: pd.DataFrame) -> dg.AssetCheckResult:
    return dg.AssetCheckResult(passed=bool(clean_attempts.notna().all().all()))


ASSETS = [raw_attempts, clean_attempts, summary]
CHECKS = [no_missing]
