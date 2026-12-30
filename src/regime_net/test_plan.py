"""The frozen settings of the narrative test. ``docs/TEST_PLAN.md`` explains each choice.

``tests/test_test_plan.py`` pins the fingerprint, so changing a setting has to be deliberate: bump
``version``, record the reason in the document, and report the change with the results.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from regime_net import gdelt, llm_scout


@dataclass(frozen=True)
class TestPlan:
    __test__ = False                       # tells pytest this is not a test class

    version: str = "narrative-v2"
    model: str = "gemini-3.8-flash"
    thinking_level: str = "low"
    reply_format: str = "json-schema"
    max_output_tokens: int = llm_scout.MAX_OUTPUT_TOKENS
    max_retries: int = llm_scout.MAX_RETRIES
    prompt_version: str = llm_scout.PROMPT_VERSION
    prompt_sha256: str = hashlib.sha256(llm_scout.PROMPT_TEMPLATE.encode()).hexdigest()
    news_filter: str = gdelt.FILTER_VERSION
    batch_hours_utc: tuple[int, ...] = gdelt.BATCH_HOURS_UTC
    test_start: str = "2026-04-01"
    horizon_days: int = 20
    daily_cutoff_utc: str = "21:00"
    embargo_minutes: int = 15
    smoothing_days: int = 5
    looks: tuple[int, ...] = (250, 500)    # test days with a known outcome at each look
    range_level: float = 0.975             # stricter than 95% because there are two looks
    block_days: int = 60

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


PLAN = TestPlan()
