"""Task 5.3: the slot choice and scheduling model modules join the 100% coverage gate (pure)."""

from tests.unit.test_check_coverage import TASK_5_3_STRICT, _load

FULL = 100.0


def test_task_5_3_modules_are_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in TASK_5_3_STRICT:
        assert strict.get(module) == FULL, module
