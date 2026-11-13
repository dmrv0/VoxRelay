"""Task 4.4: the new masking modules join the 100% coverage gate (pure)."""

from tests.unit.test_check_coverage import TASK_4_4_STRICT, _load

FULL = 100.0


def test_task_4_4_modules_are_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in TASK_4_4_STRICT:
        assert strict.get(module) == FULL, module
