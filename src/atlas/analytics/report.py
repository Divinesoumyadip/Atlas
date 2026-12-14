"""A class report a teacher can open: charts as PNG and a spreadsheet with live formulas."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from openpyxl import Workbook
from openpyxl.styles import Font


def charts(frame: pd.DataFrame, out: Path) -> Path:
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    share = frame.groupby("skill", as_index=False)["correct"].mean()
    sns.barplot(share, x="correct", y="skill", ax=left, color="#2255c4")
    left.set(xlabel="Share correct", ylabel="", xlim=(0, 1), title="By skill")
    right.hist(frame["seconds"].clip(upper=200), bins=40, color="#1b2440")
    right.set(xlabel="Seconds (capped at 200)", title="Time per question")
    figure.savefig(out, dpi=120)
    plt.close(figure)
    return out


def spreadsheet(frame: pd.DataFrame, out: Path) -> Path:
    """Raw rows on one sheet; the summary is formulas, so edits to the rows carry through."""
    book = Workbook()
    summary = book.active
    assert summary is not None
    summary.title = "Summary"
    rows = book.create_sheet("Attempts")
    rows.append(["student", "skill", "level", "correct"])
    # tolist() gives plain Python numbers, which openpyxl writes as numbers.
    columns = [frame[c].tolist() for c in ("student", "skill", "level", "correct")]
    for record in zip(*columns, strict=True):
        rows.append(list(record))
    summary.append(["Skill", "Attempts", "Share correct"])
    last = len(frame) + 1
    for i, skill in enumerate(sorted(frame["skill"].unique()), start=2):
        summary.append(
            [
                skill,
                f"=COUNTIF(Attempts!$B$2:$B${last},A{i})",
                f"=AVERAGEIF(Attempts!$B$2:$B${last},A{i},Attempts!$D$2:$D${last})",
            ]
        )
        summary.cell(i, 3).number_format = "0%"
    for cell in summary[1]:
        cell.font = Font(bold=True)
    summary.column_dimensions["A"].width = 16
    book.save(out)
    return out
