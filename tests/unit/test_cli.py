"""Task 1.3 (builder): CLI behaviour that needs no database (usage, exit codes, error hygiene)."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

import pytest

from tests.support import SETTINGS_ENV_VARS, manifest_entry, write_manifest
from voxrelay import cli

SENTINEL = "never-printed-sentinel"
EXIT_FAILED = 1
EXIT_REJECTED = 2


def _last_event(err: str) -> dict[str, object]:
    parsed: dict[str, object] = json.loads(err.strip().splitlines()[-1])
    return parsed


def _json_events(err: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in err.splitlines() if line.startswith("{")]


def test_missing_manifest_is_rejected_before_any_connection(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code = cli.main(["ingest", "--manifest", str(tmp_path / "missing.json")])

    captured = capsys.readouterr()
    assert code == EXIT_REJECTED
    assert captured.out == ""
    assert "error: invalid_manifest" in captured.err
    assert _json_events(captured.err)[-1]["event"] == "cli.rejected"
    assert _json_events(captured.err)[-1]["error_code"] == "invalid_manifest"


def test_missing_configuration_exits_one_without_leaking(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    manifest = write_manifest(tmp_path / "m.json", [manifest_entry()])

    code = cli.main(["ingest", "--manifest", str(manifest)])

    event = _last_event(capsys.readouterr().err)
    assert code == EXIT_FAILED
    assert event["event"] == "cli.failed"
    assert event["error_class"] == "ConfigError"


def test_unexpected_error_exits_one_and_logs_only_its_type(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_settings_env.setenv("APP_DB_PASSWORD", SENTINEL)

    def _boom(dsn: str) -> NoReturn:
        raise RuntimeError(f"{SENTINEL} {dsn}")

    clean_settings_env.setattr(cli, "connect", _boom)

    code = cli.main(["create-api-key", "acme"])

    captured = capsys.readouterr()
    assert code == EXIT_FAILED
    assert captured.out == ""
    assert SENTINEL not in captured.err
    assert _last_event(captured.err)["error_class"] == "RuntimeError"


def test_usage_errors_exit_two_like_argparse(capsys: pytest.CaptureFixture[str]) -> None:
    for argv in ([], ["nope"], ["create-api-key"], ["ingest", "--bogus"]):
        with pytest.raises(SystemExit) as excinfo:
            cli.main(argv)
        assert excinfo.value.code == EXIT_REJECTED
    assert capsys.readouterr().out == ""


def test_ingest_defaults_match_the_compose_mounts() -> None:
    args = cli._build_parser().parse_args(["ingest"])

    assert args.manifest == Path("/app/manifest.json")
    assert args.seed_acme is False


def test_module_runs_as_a_script(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k not in SETTINGS_ENV_VARS}

    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-m", "voxrelay.cli", "ingest", "--manifest", str(tmp_path / "none.json")],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )

    assert result.returncode == EXIT_REJECTED
    assert result.stdout == ""
    assert _json_events(result.stderr)[-1]["event"] == "cli.rejected"
