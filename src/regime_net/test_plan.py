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

    version: str = "narrative-v4"
    model: str = "phi4:14b"                # run locally with Ollama
    model_digest: str = "ac896e5b8b34a1f4efa7b14d7520725140d5512484457fab45d2a4ea14c69dba"
    temperature: int = 0
    seed: int = 0
    context_tokens: int = 4096
    reply_format: str = "json-schema"
    max_output_tokens: int = 300
    max_retries: int = 0                   # the same request always gets the same answer
    prompt_version: str = llm_scout.PROMPT_VERSION
    prompt_sha256: str = hashlib.sha256(llm_scout.PROMPT_TEMPLATE.encode()).hexdigest()
    news_filter: str = gdelt.FILTER_VERSION
    batch_hours_utc: tuple[int, ...] = gdelt.BATCH_HOURS_UTC
    test_start: str = "2025-01-01"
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
