"""Task 1.2 (builder): migrate failure paths that need no database."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import SecretStr

from voxrelay.config import ConfigError, Settings
from voxrelay.db import migrate

SENTINEL = "never-printed-sentinel"


def _settings(*, app: bool, api: bool) -> Settings:
    return Settings(
        postgres_password=SecretStr(SENTINEL),
        app_db_password=SecretStr(SENTINEL) if app else None,
        api_db_password=SecretStr(SENTINEL) if api else None,
    )


@pytest.mark.parametrize(
    ("app", "api", "variable"),
    [(False, True, "APP_DB_PASSWORD"), (True, False, "API_DB_PASSWORD")],
)
def test_run_requires_both_login_passwords_before_connecting(
    clean_settings_env: pytest.MonkeyPatch, app: bool, api: bool, variable: str
) -> None:
    with pytest.raises(ConfigError) as excinfo:
        migrate.run(_settings(app=app, api=api))

    assert variable in str(excinfo.value)
    assert SENTINEL not in str(excinfo.value)


def test_main_returns_one_when_configuration_is_incomplete(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_settings_env.setenv("POSTGRES_PASSWORD", SENTINEL)

    assert migrate.main() == 1

    err = capsys.readouterr().err
    assert SENTINEL not in err
    last = json.loads(err.strip().splitlines()[-1])
    assert last["event"] == "migrate.failed"
    assert last["error_class"] == "ConfigError"


def test_main_returns_one_on_invalid_settings(
    clean_settings_env: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clean_settings_env.setenv("POSTGRES_PORT", SENTINEL)

    assert migrate.main() == 1

    err = capsys.readouterr().err
    assert SENTINEL not in err
    assert json.loads(err.strip().splitlines()[-1])["error_class"] == "ValidationError"


def test_module_entry_point_exits_nonzero_without_configuration() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "voxrelay.db.migrate"],
        env={"PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 1
    assert "migrate.failed" in result.stderr
    assert json.loads(result.stderr.strip().splitlines()[-1])["logger"] == "voxrelay.db.migrate"


def test_discover_ignores_files_that_are_not_sql(tmp_path: Path) -> None:
    (tmp_path / "0001_first.sql").write_text("SELECT 1;\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("notes\n", encoding="utf-8")

    assert [m.version for m in migrate.discover(tmp_path)] == [1]


def test_discover_rejects_a_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(migrate.MigrationError, match="migrations directory missing"):
        migrate.discover(tmp_path / "does-not-exist")


@pytest.mark.parametrize("files", [[], ["README.md", "notes.txt"]])
def test_discover_rejects_a_directory_without_sql_files(tmp_path: Path, files: list[str]) -> None:
    for name in files:
        (tmp_path / name).write_text("x\n", encoding="utf-8")

    with pytest.raises(migrate.MigrationError, match="no migrations found"):
        migrate.discover(tmp_path)
