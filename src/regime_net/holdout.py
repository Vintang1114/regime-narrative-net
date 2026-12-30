"""The locked research holdout for the warning models (used by ``regime-evaluate``).

Every day from :data:`HOLDOUT_START` on is a locked holdout. A run that reaches it must name an
idea written in ``docs/HOLDOUT_LOG.md`` (``--holdout-look IDEA_ID``) that has not had its one look
and has a reading rule (``### Per idea`` under ``## Reading rule``), written before the look, that says
how the look is judged. :func:`verdict` applies the shared part of that rule, including the
multiple-look correction (:func:`family_size`, :func:`corrected_level`).
"""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from pathlib import Path

HOLDOUT_START = date(2026, 1, 1)
DEFAULT_END = date(2025, 12, 31)
HOLDOUT_LOG = Path(__file__).resolve().parents[2] / "docs" / "HOLDOUT_LOG.md"


IDEA_COLUMNS = ("id", "date written", "rules", "holdout look date", "result")
# Fixed in the "Reading rule" section of docs/HOLDOUT_LOG.md before any look; never varied.
MIN_ONSETS = 5
_RULE_LINE = re.compile(r"^- `([^`]+)`:\s*(.+)$")
# The pinned start may fall on a market holiday or weekend; the first bar can be this much later.
START_SLACK = timedelta(days=4)


def _sections(path: Path):
    """Yield ``(heading, stripped line)`` for lines outside HTML comments and code fences."""
    in_comment = False
    fence = heading = ""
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
            heading = line
            continue
        yield heading, line


def logged_ideas(path: Path = HOLDOUT_LOG) -> dict[str, dict[str, str]]:
    """Rows of the table under ``## Ideas`` that have an id, a date written and rules.

    Text inside HTML comments and code fences is ignored, and so is any other table.
    """
    if not path.exists():
        return {}
    ideas: dict[str, dict[str, str]] = {}
    for heading, line in _sections(path):
        in_ideas = heading.startswith("## ") and heading.lstrip("#").strip().lower() == "ideas"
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


def reading_rules(path: Path = HOLDOUT_LOG) -> dict[str, str]:
    """Per-idea reading rules: list items ``- `id`: rule`` under ``### Per idea``.

    An item may wrap onto indented continuation lines; a blank line or a new item ends it.
    """
    if not path.exists():
        return {}
    rules: dict[str, str] = {}
    current = None
    for heading, line in _sections(path):
        if not (heading.startswith("### ") and heading.lstrip("#").strip().lower() == "per idea"):
            current = None
            continue
        m = _RULE_LINE.match(line)
        if m:
            current = m.group(1).strip()
            rules[current] = m.group(2).strip()
        elif line and current and not line.startswith(("-", "*", "|")):
            rules[current] += " " + line
        else:
            current = None
    return {k: v for k, v in rules.items() if v}


def data_start_for(idea_id: str, path: Path | None = None) -> date:
    """The fixed first data day of ``idea_id``: its line ``- `id`: YYYY-MM-DD`` under ``## Data start``.

    Raises ``ValueError`` if there is no such line, more than one, or it is not an ISO date.
    """
    path = path or HOLDOUT_LOG
    values = []
    if path.exists():
        for heading, line in _sections(path):
            m = _RULE_LINE.match(line)
            in_section = heading.startswith("## ") and heading.lstrip("#").strip().lower() == "data start"
            if in_section and m and m.group(1).strip() == idea_id:
                values.append(m.group(2).strip())
    if len(values) != 1:
        raise ValueError(f"holdout idea {idea_id!r} needs exactly one data start in {path.name} "
                         f"(a line under '## Data start'), found {len(values)}.")
    return date.fromisoformat(values[0])


def look_start(con, idea_id: str, path: Path | None = None) -> date:
    """:func:`data_start_for` for a holdout look, refused if the DB's SPY prices begin after it."""
    start = data_start_for(idea_id, path)
    first = con.execute("SELECT min(ts) FROM prices WHERE symbol = 'SPY'").fetchone()[0]
    if first is None or first.date() > start + START_SLACK:
        raise ValueError(f"holdout look {idea_id!r} needs SPY prices from {start}, but the database "
                         f"{'has none' if first is None else f'starts {first.date()}'}. Backfill first.")
    return start


def _exploratory(row: dict[str, str]) -> bool:
    return row["rules"].upper().startswith("EXPLORATORY")


def first_look_date(path: Path = HOLDOUT_LOG) -> str | None:
    """ISO date of the earliest holdout look written in the log, or ``None`` before any look."""
    return min((r["holdout look date"] for r in logged_ideas(path).values() if r["holdout look date"]),
               default=None)


def family_size(path: Path = HOLDOUT_LOG) -> int:
    """K: the non-exploratory ids in the Ideas table, frozen on the day of the first look."""
    first = first_look_date(path)
    return sum(not _exploratory(r) and (first is None or r["date written"] <= first)
               for r in logged_ideas(path).values())


def added_after_first_look(idea_id: str, path: Path = HOLDOUT_LOG) -> bool:
    """True if the idea was written after the day of the first look: it can only be descriptive."""
    first = first_look_date(path)
    return first is not None and logged_ideas(path)[idea_id]["date written"] > first


def corrected_level(k: int) -> float:
    """Level of the range a success needs when K ids share the holdout: ``1 - 0.05 / K``."""
    if k < 1:
        raise ValueError("K must be >= 1")
    return 1 - 0.05 / k


def verdict(lo: float, hi: float, bound: float = 0.0, n_onsets: int | None = None, *,
            corrected: tuple[float, float] | None = None, descriptive: bool = False) -> str:
    """Read one look by the holdout log's reading rule: success / wrong direction / inconclusive.

    ``lo``-``hi`` is the metric's 95% range; success means it lies wholly above ``bound``. Pass
    ``n_onsets`` for a claim about events: fewer than :data:`MIN_ONSETS` is always inconclusive.

    For a holdout look pass ``corrected``, the same metric's range at
    :func:`corrected_level` of :func:`family_size`; it then decides instead of ``lo``-``hi``.
    ``descriptive`` (an id added after the first look) gives no success verdict at all.
    """
    if descriptive:
        return "descriptive"
    if corrected is not None:
        lo, hi = corrected
    if n_onsets is not None and n_onsets < MIN_ONSETS:
        return "inconclusive"
    if math.isnan(lo) or math.isnan(hi) or lo <= bound <= hi:
        return "inconclusive"
    return "success" if lo > bound else "wrong direction"


def logged_idea_ids(path: Path = HOLDOUT_LOG) -> set[str]:
    """Ids of the ideas written in the holdout log."""
    return set(logged_ideas(path))


def check_holdout(end: date, holdout_look: str | None, log_path: Path = HOLDOUT_LOG) -> str | None:
    """Refuse any run that reaches the holdout unless it names an unused idea in the holdout log
    that has a reading rule. Returns :func:`look_notice` for an allowed look, else ``None``."""
    if end < HOLDOUT_START:
        if holdout_look:
            raise ValueError(f"--holdout-look needs --end on or after {HOLDOUT_START}; "
                             f"--end {end} sees no holdout days and would waste the idea's one look.")
        return None
    if not holdout_look:
        raise ValueError(f"--end {end} reaches the locked holdout (from {HOLDOUT_START}). "
                         "Pass --holdout-look IDEA_ID for an idea written in docs/HOLDOUT_LOG.md.")
    row = logged_ideas(log_path).get(holdout_look)
    if row is None:
        raise ValueError(f"holdout idea {holdout_look!r} is not in {log_path.name} (with date and rules). "
                         "Write the idea and its rules there before its holdout look.")
    if row["holdout look date"] or row["result"]:
        raise ValueError(f"holdout idea {holdout_look!r} already had its one holdout look.")
    rule = reading_rules(log_path).get(holdout_look)
    if not rule:
        raise ValueError(f"holdout idea {holdout_look!r} has no reading rule in {log_path.name} "
                         "(a line under '### Per idea'). Write how its look will be read before the look.")
    notice = look_notice(holdout_look, rule)
    if _exploratory(row):
        return notice + "\nExploratory: no success verdict."
    if added_after_first_look(holdout_look, log_path):
        return notice + "\nAdded after the first look: descriptive only, no success verdict."
    k = family_size(log_path)
    return notice + (f"\nMultiple looks: K={k}, so success needs the range at level "
                     f"{corrected_level(k):.4f} to be above 0; print the 95% range too.")


def look_notice(idea_id: str, rule: str) -> str:
    """The text printed before a holdout look: the idea's reading rule and the shared rule."""
    return (f"Holdout look {idea_id!r}, read by this rule (written before the look): {rule}\n"
            f"Event claims with fewer than {MIN_ONSETS} scored onsets are inconclusive; a 95% range "
            "that includes the bound is inconclusive; the result is reported whatever it shows; no re-looks.")
