"""Task 6.1: the CRM limiter joins the strict coverage gate (pure)."""

from tests.unit.test_check_coverage import _load

FULL = 100.0


def test_crm_limiter_is_strict_at_100_percent() -> None:
    assert _load().STRICT_MODULES.get("src/voxrelay/crm/limiter.py") == FULL
