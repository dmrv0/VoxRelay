"""Task 5.1: the extract step and the extraction model join the 100% coverage gate (pure)."""

from tests.unit.test_check_coverage import TASK_5_1_STRICT, _load

FULL = 100.0


def test_task_5_1_modules_are_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in TASK_5_1_STRICT:
        assert strict.get(module) == FULL, module
