"""Attempt logs as pandas tables: messy input, cleaning, outliers and a first look."""

import numpy as np
import pandas as pd

from atlas.mastery.simulate import SKILLS, simulate


def messy_log(students: int, seed: int) -> pd.DataFrame:
    """Simulated attempts with faults planted on purpose, so cleaning can be scored."""
    frame = pd.DataFrame(
        [(a.student, SKILLS[a.skill], a.level, a.correct) for a in simulate(students, seed)],
        columns=["student", "skill", "level", "correct"],
    )
    rng = np.random.default_rng(seed)
    n = len(frame)
    frame["seconds"] = rng.lognormal(np.log(40), 0.5, n) * (1 + 0.3 * (frame["level"] - 2))
    frame["planted_outlier"] = rng.random(n) < 0.01
    frame.loc[frame["planted_outlier"], "seconds"] *= 30  # tab left open
    frame.loc[rng.random(n) < 0.03, "seconds"] = np.nan
    frame.loc[rng.random(n) < 0.02, "skill"] = None
    return pd.concat([frame, frame.sample(frac=0.01, random_state=seed)]).sort_index(kind="stable")


def clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop repeats and rows with no skill; fill missing times with that level's median."""
    once = frame[~frame.index.duplicated()]
    known = once.dropna(subset=["skill"]).copy()
    missing = int(known["seconds"].isna().sum())
    known["seconds"] = known["seconds"].fillna(
        known.groupby("level")["seconds"].transform("median")
    )
    return known, {
        "duplicates_dropped": len(frame) - len(once),
        "no_skill_dropped": len(once) - len(known),
        "times_filled": missing,
    }


def flag_outliers(seconds: pd.Series, limit: float = 3.5) -> pd.Series:
    """Robust z-score on log time: median and MAD are not dragged by the outliers themselves."""
    logs = np.log(seconds)
    mad = (logs - logs.median()).abs().median()
    if not mad:
        return pd.Series(False, index=seconds.index)
    return pd.Series((0.6745 * (logs - logs.median()) / mad) > limit)


def explore(frame: pd.DataFrame) -> dict[str, object]:
    by_skill = frame.groupby("skill")["correct"].agg(["count", "mean"])
    return {
        "rows": len(frame),
        "students": int(frame["student"].nunique()),
        "accuracy_by_skill": by_skill["mean"].round(3).to_dict(),
        "accuracy_by_level": frame.groupby("level")["correct"].mean().round(3).to_dict(),
        "seconds_quantiles": frame["seconds"].quantile([0.5, 0.95, 0.99]).round(1).to_dict(),
    }
