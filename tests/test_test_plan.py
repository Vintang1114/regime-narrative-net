from pathlib import Path

from regime_net import uncertainty, volatility
from regime_net.test_plan import PLAN

DOC = Path(__file__).resolve().parents[1] / "docs" / "TEST_PLAN.md"


def test_plan_is_frozen():
    # If this fails you changed the test plan. Bump its version and record why in docs/TEST_PLAN.md.
    assert PLAN.fingerprint() == "0c7c8af251219773"


def test_code_matches_plan():
    assert PLAN.block_days == uncertainty.BLOCK_DAYS
    assert PLAN.horizon_days == volatility.VolConfig().horizon


def test_document_names_the_frozen_settings():
    text = DOC.read_text()
    for value in (PLAN.version, PLAN.model, PLAN.prompt_version, PLAN.news_filter, *map(str, PLAN.looks)):
        assert value in text, value
