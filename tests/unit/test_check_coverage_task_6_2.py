"""Task 6.2: the CRM modules and the touched queue/step modules sit in the 100% coverage gate."""

from tests.unit.test_check_coverage import _load

FULL = 100.0
TASK_6_2_STRICT = (
    "src/voxrelay/crm/body.py",
    "src/voxrelay/crm/client.py",
    "src/voxrelay/crm/sync.py",
    "src/voxrelay/steps/crm_sync.py",
    "src/voxrelay/queue/claim.py",
    "src/voxrelay/queue/jobs.py",
    "src/voxrelay/steps/extract.py",
)


def test_task_6_2_modules_are_strict_at_100_percent() -> None:
    strict = _load().STRICT_MODULES

    for module in TASK_6_2_STRICT:
        assert strict.get(module) == FULL, module
