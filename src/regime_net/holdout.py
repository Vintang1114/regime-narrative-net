"""The locked research holdout for the warning models (used by ``regime-evaluate``).

Every day from :data:`HOLDOUT_START` on is a locked holdout. A run that reaches it must name an
idea written in ``docs/HOLDOUT_LOG.md`` (``--holdout-look IDEA_ID``) that has not had its one look.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

HOLDOUT_START = date(2026, 1, 1)
DEFAULT_END = date(2025, 12, 31)
HOLDOUT_LOG = Path(__file__).resolve().parents[2] / "docs" / "HOLDOUT_LOG.md"


IDEA_COLUMNS = ("id", "date written", "rules", "holdout look date", "result")


def logged_ideas(path: Path = HOLDOUT_LOG) -> dict[str, dict[str, str]]:
    """Rows of the table under ``## Ideas`` that have an id, a date written and rules.

    Text inside HTML comments and code fences is ignored, and so is any other table.
    """
    if not path.exists():
        return {}
    ideas: dict[str, dict[str, str]] = {}
    in_ideas = in_comment = False
    fence = ""
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if fence:
            fence = "" if line.startswith(fence) else fence
            continue
        if in_comment:
            in_comment = "-->" not in line
            continue
        if line.startswith(("```", "~~~")):
            fence = line[:3]
            continue
        if "<!--" in line:
            in_comment = "-->" not in line.split("<!--", 1)[1]
            continue
        if line.startswith("#"):
            in_ideas = line.lstrip("#").strip().lower() == "ideas" and line.startswith("## ")
            continue
        if not (in_ideas and line.startswith("|")):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        cells += [""] * (len(IDEA_COLUMNS) - len(cells))
        row = dict(zip(IDEA_COLUMNS, cells, strict=False))
        if row["id"].lower() == "id" or set(row["id"]) <= set("-: "):
            continue
        if row["id"] and row["date written"] and row["rules"]:
            ideas[row["id"]] = row
    return ideas


def logged_idea_ids(path: Path = HOLDOUT_LOG) -> set[str]:
    """Ids of the ideas written in the holdout log."""
    return set(logged_ideas(path))


def check_holdout(end: date, holdout_look: str | None, log_path: Path = HOLDOUT_LOG) -> None:
    """Refuse any run that reaches the holdout unless it names an unused idea in the holdout log."""
    if end < HOLDOUT_START:
        if holdout_look:
            raise ValueError(f"--holdout-look needs --end on or after {HOLDOUT_START}; "
                             f"--end {end} sees no holdout days and would waste the idea's one look.")
        return
    if not holdout_look:
        raise ValueError(f"--end {end} reaches the locked holdout (from {HOLDOUT_START}). "
                         "Pass --holdout-look IDEA_ID for an idea written in docs/HOLDOUT_LOG.md.")
    row = logged_ideas(log_path).get(holdout_look)
    if row is None:
        raise ValueError(f"holdout idea {holdout_look!r} is not in {log_path.name} (with date and rules). "
                         "Write the idea and its rules there before its holdout look.")
    if row["holdout look date"] or row["result"]:
        raise ValueError(f"holdout idea {holdout_look!r} already had its one holdout look.")
