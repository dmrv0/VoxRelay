"""Task 2.3: CLI usage and configuration errors of worker/status/reprocess (no database)."""

import json

import pytest

from tests.cli_util import run_cli

EXIT_REJECTED = 2

USAGE_ERRORS = [
    ["status"],
    ["reprocess"],
    ["reprocess", "demo"],
    ["reprocess", "demo", "call_001", "--all-failed"],
    ["worker", "--lease-seconds", "abc"],
    ["worker", "--bogus"],
    ["status", "demo", "--bogus"],
]
INVALID_WORKER_CONFIGS = [
    ["worker", "--lease-seconds", "0"],
    ["worker", "--lease-seconds", "5", "--heartbeat-seconds", "5"],
    ["worker", "--poll-seconds", "0"],
    ["worker", "--worker-id", "bad id"],
]


@pytest.mark.parametrize("argv", USAGE_ERRORS)
def test_usage_errors_exit_two(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    assert run_cli(argv) == EXIT_REJECTED
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("argv", INVALID_WORKER_CONFIGS)
def test_invalid_worker_config_is_rejected_before_connecting(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    assert run_cli(argv) == EXIT_REJECTED

    captured = capsys.readouterr()
    events = [json.loads(line) for line in captured.err.splitlines() if line.startswith("{")]
    assert captured.out == ""
    assert events[-1]["event"] == "cli.rejected"
    assert events[-1]["error_code"] == "invalid_worker_config"
