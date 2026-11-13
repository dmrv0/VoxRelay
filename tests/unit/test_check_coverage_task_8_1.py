"""Task 8.1: the demo extractor joins the 100% coverage gate."""

from tests.unit.test_check_coverage import _load

FULL = 100.0
TASK_8_1_STRICT = ("src/voxrelay/llm/demo_extract.py",)


def test_task_8_1_modules_are_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in TASK_8_1_STRICT:
        assert strict.get(module) == FULL, module
