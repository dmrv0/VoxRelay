"""Task 5.2: the request resolver module join the 100% coverage gate (pure)."""

from tests.unit.test_check_coverage import TASK_5_2_STRICT, _load

FULL = 100.0


def test_task_5_2_modules_are_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in TASK_5_2_STRICT:
        assert strict.get(module) == FULL, module
