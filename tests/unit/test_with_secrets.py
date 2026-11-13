"""scripts/with-secrets.sh: fill declared-but-empty secrets from the runtime file, then exec."""

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.support import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "with-secrets.sh"
FILE_BODY = (
    "POSTGRES_PASSWORD=pg-from-file\n"
    "APP_DB_PASSWORD=app-from-file\n"
    "API_DB_PASSWORD=api-from-file\n"
    "TRANSCRIPT_KEY=a+b/c==\n"
    "OTHER=nope\n"
)
EXIT_CODE = 7
SENTINEL = "sentinel-value-1f3a"
SHELLS = [shell for shell in ("/bin/sh", shutil.which("dash"), shutil.which("bash")) if shell]
PRINT = (
    'printf "%s|%s|%s|%s|%s" "${POSTGRES_PASSWORD-UNSET}" "${APP_DB_PASSWORD-UNSET}"'
    ' "${API_DB_PASSWORD-UNSET}" "${TRANSCRIPT_KEY-UNSET}" "${OTHER-UNSET}"'
)


@pytest.fixture
def secrets_file(tmp_path: Path) -> Path:
    path = tmp_path / "runtime.env"
    path.write_text(FILE_BODY, encoding="utf-8")
    return path


SENTINEL = "sentinel-value-1f3a"


def _run(
    shell: str, secrets_file: Path, extra_env: dict[str, str], *command: str
) -> subprocess.CompletedProcess[str]:
    env = {"PATH": "/usr/bin:/bin", "VOXRELAY_SECRETS_FILE": str(secrets_file), **extra_env}
    return subprocess.run(  # noqa: S603
        [shell, str(SCRIPT), *(command or ("sh", "-c", PRINT))],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


@pytest.mark.parametrize("shell", SHELLS)
def test_empty_declared_variables_are_filled_and_undeclared_stay_unset(
    shell: str, secrets_file: Path
) -> None:
    result = _run(shell, secrets_file, {"POSTGRES_PASSWORD": "", "TRANSCRIPT_KEY": ""})

    assert result.returncode == 0, result.stderr
    assert result.stdout == "pg-from-file|UNSET|UNSET|a+b/c==|UNSET"


@pytest.mark.parametrize("shell", SHELLS)
def test_a_value_already_in_the_environment_wins(shell: str, secrets_file: Path) -> None:
    result = _run(shell, secrets_file, {"POSTGRES_PASSWORD": "from-dot-env", "APP_DB_PASSWORD": ""})

    assert result.stdout == "from-dot-env|app-from-file|UNSET|UNSET|UNSET"


def test_only_the_four_secrets_are_ever_filled(secrets_file: Path) -> None:
    result = _run("/bin/sh", secrets_file, {"OTHER": ""})

    assert result.stdout == "UNSET|UNSET|UNSET|UNSET|"


def test_missing_file_is_fine_when_nothing_is_empty(tmp_path: Path) -> None:
    result = _run("/bin/sh", tmp_path / "absent.env", {"POSTGRES_PASSWORD": "x"})

    assert result.returncode == 0, result.stderr
    assert result.stdout == "x|UNSET|UNSET|UNSET|UNSET"


def test_missing_file_with_an_empty_secret_fails_without_leaking(tmp_path: Path) -> None:
    result = _run("/bin/sh", tmp_path / "absent.env", {"APP_DB_PASSWORD": ""})

    assert result.returncode != 0
    assert result.stdout == ""
    assert "APP_DB_PASSWORD" in result.stderr


def test_missing_key_in_the_file_fails(tmp_path: Path) -> None:
    path = tmp_path / "partial.env"
    path.write_text(f"POSTGRES_PASSWORD={SENTINEL}\n", encoding="utf-8")

    result = _run("/bin/sh", path, {"API_DB_PASSWORD": ""})

    assert result.returncode != 0
    assert "API_DB_PASSWORD" in result.stderr
    assert SENTINEL not in result.stderr


def test_default_file_location_is_the_app_volume_never_the_admin_one() -> None:
    text = SCRIPT.read_text(encoding="utf-8")

    assert "/run/voxrelay-secrets-app/runtime.env" in text
    assert "voxrelay-secrets-admin" not in text


def test_the_default_file_is_read_when_the_variable_is_not_set(tmp_path: Path) -> None:
    sandbox = tmp_path / "wrapper.sh"
    default = "/run/voxrelay-secrets-app/runtime.env"
    sandbox.write_text(
        SCRIPT.read_text(encoding="utf-8").replace(default, str(tmp_path / "default.env")),
        encoding="utf-8",
    )
    (tmp_path / "default.env").write_text(FILE_BODY, encoding="utf-8")

    result = subprocess.run(  # noqa: S603
        ["/bin/sh", str(sandbox), "sh", "-c", PRINT],
        env={"PATH": "/usr/bin:/bin", "APP_DB_PASSWORD": ""},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert result.stdout == "UNSET|app-from-file|UNSET|UNSET|UNSET"


def test_exec_replaces_the_shell_and_keeps_arguments_and_exit_code(secrets_file: Path) -> None:
    result = _run("/bin/sh", secrets_file, {}, "sh", "-c", 'echo "$1 $2"; exit 7', "_", "a b", "c")

    assert result.stdout == "a b c\n"
    assert result.returncode == EXIT_CODE


def test_no_command_is_a_usage_error(secrets_file: Path) -> None:
    bare = subprocess.run(  # noqa: S603
        ["/bin/sh", str(SCRIPT)],
        env={"PATH": "/usr/bin:/bin", "VOXRELAY_SECRETS_FILE": str(secrets_file)},
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert bare.returncode != 0
    assert "usage" in bare.stderr
