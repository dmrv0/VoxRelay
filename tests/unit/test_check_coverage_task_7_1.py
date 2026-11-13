"""Task 7.1: the API authentication module (tenant resolution) joins the 100% coverage gate."""

from tests.unit.test_check_coverage import _load

FULL = 100.0
TASK_7_1_STRICT = ("src/voxrelay/api/auth.py",)


def test_task_7_1_modules_are_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in TASK_7_1_STRICT:
        assert strict.get(module) == FULL, module
