import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_skills import build, read_checklist, render  # noqa: E402

STATUS = json.loads((ROOT / "scripts" / "skills_status.json").read_text())


def test_every_checklist_item_is_listed() -> None:
    sections = read_checklist((ROOT / "docs" / "checklist.md").read_text())
    total = sum(len(items) for _, _, items in sections)
    assert total == 748  # 679 main + 69 supplement
    assert render().count("\n- [") == total


def test_skills_file_is_up_to_date() -> None:
    assert (ROOT / "SKILLS.md").read_text() == render()


def test_every_done_item_points_to_real_files() -> None:
    for item, where in STATUS["done"].items():
        for path in where.split(", "):
            assert (ROOT / path).exists(), f"{item}: {path} is missing"


@pytest.mark.parametrize(
    "status",
    [
        {"done": {"Nope": "x"}, "not_applicable": {}, "planned": {}},
        {"done": {"A": "x"}, "not_applicable": {"A": "why"}, "planned": {}},
    ],
)
def test_bad_status_is_rejected(status: dict[str, dict[str, str]]) -> None:
    with pytest.raises(ValueError):
        build("### S\n[ ] A\n", status)
