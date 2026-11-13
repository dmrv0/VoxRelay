"""Phase 6 review fixes: the CRM outbox store and the CRM-written SQL sit in the 100% gate."""

from tests.unit.test_check_coverage import _load

FULL = 100.0
TASK_6_2B_STRICT = (
    "src/voxrelay/crm/store.py",
    "src/voxrelay/crm/written.py",
)


def test_task_6_2b_modules_are_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in TASK_6_2B_STRICT:
        assert strict.get(module) == FULL, module
