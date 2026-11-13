"""Task 4.4: usage rules of `cli reprocess --from-step` (no database)."""

import pytest

from tests.cli_util import run_cli

EXIT_REJECTED = 2

USAGE_ERRORS = [
    ["reprocess", "demo", "--from-step", "mask"],
    ["reprocess", "demo", "--from-step", "mask", "call_001", "--all"],
    ["reprocess", "demo", "--from-step", "mask", "--all-failed"],
    ["reprocess", "demo", "--from-step", "transcribe", "--all"],
    ["reprocess", "demo", "--from-step", "done", "--all"],
    ["reprocess", "demo", "--all"],
    ["reprocess", "demo", "call_001", "--all"],
]


@pytest.mark.parametrize("argv", USAGE_ERRORS)
def test_usage_errors_exit_two(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    assert run_cli(argv) == EXIT_REJECTED
    assert capsys.readouterr().out == ""
