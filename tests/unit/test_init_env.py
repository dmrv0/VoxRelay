"""Task 1.1: scripts/init-env.sh generates a local .env from .env.example."""

import base64
import os
import re
import stat
import subprocess
from pathlib import Path

import pytest

from tests.support import REPO_ROOT, SETTINGS_ENV_VARS
from voxrelay.config import Settings, load_settings

SCRIPT = REPO_ROOT / "scripts" / "init-env.sh"
EXAMPLE = REPO_ROOT / ".env.example"
PASSWORD_RE = re.compile(r"^[0-9a-f]{48}$")
PASSWORD_KEYS = ("POSTGRES_PASSWORD", "APP_DB_PASSWORD", "API_DB_PASSWORD")
KEY_BYTES = 32
KEY_LINE_RE = re.compile(r"^([A-Z][A-Z0-9_]*)=(.*)$")
FAILURE = 1
# Read by `docker compose` at build time (a build arg), not by `Settings`.
COMPOSE_BUILD_VARS = ("LOCAL_STT", "MANIFEST_PATH", "RECORDINGS_DIR")
OWNER_ONLY = 0o600


def _pairs(path: Path) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match = KEY_LINE_RE.match(line)
        if match:
            pairs.append((match.group(1), match.group(2)))
    return pairs


def _run(
    env_file: Path, example: Path = EXAMPLE, umask: str = "022"
) -> subprocess.CompletedProcess[str]:
    """Run the script under /bin/bash (3.2 on macOS) with a minimal PATH and a chosen umask."""
    env = {"PATH": "/usr/bin:/bin", "ENV_FILE": str(env_file), "ENV_EXAMPLE": str(example)}
    command = ["/bin/bash", "-c", f'umask {umask}; exec /bin/bash "$0"', str(SCRIPT)]
    return subprocess.run(  # noqa: S603
        command, env=env, capture_output=True, text=True, check=False, timeout=60
    )


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    out.mkdir()
    return out / ".env"


def test_init_env_writes_every_example_key(env_file: Path) -> None:
    result = _run(env_file)

    assert result.returncode == 0, result.stderr
    assert [key for key, _ in _pairs(env_file)] == [key for key, _ in _pairs(EXAMPLE)]
    assert [path.name for path in env_file.parent.iterdir()] == [".env"]


def test_init_env_generates_strong_distinct_secrets(env_file: Path, tmp_path: Path) -> None:
    assert _run(env_file).returncode == 0
    values = dict(_pairs(env_file))

    passwords = [values[key] for key in PASSWORD_KEYS]
    assert all(PASSWORD_RE.match(password) for password in passwords)
    assert len(set(passwords)) == len(passwords)
    key_bytes = base64.b64decode(values["TRANSCRIPT_KEY"], validate=True)
    assert len(key_bytes) == KEY_BYTES

    second = tmp_path / "second" / ".env"
    second.parent.mkdir()
    assert _run(second).returncode == 0
    second_values = dict(_pairs(second))
    assert all(second_values[key] != values[key] for key in PASSWORD_KEYS)
    assert second_values["TRANSCRIPT_KEY"] != values["TRANSCRIPT_KEY"]


def test_init_env_defaults(env_file: Path) -> None:
    assert _run(env_file).returncode == 0
    values = dict(_pairs(env_file))

    assert values["POSTGRES_DB"] == "voxrelay"
    assert values["POSTGRES_USER"] == "voxrelay_admin"
    assert values["POSTGRES_HOST"] == "postgres"
    assert values["POSTGRES_PORT"] == "5432"
    assert values["CRM_BASE_URL"] == "http://crm-mock:8080"
    assert values["GROQ_API_KEY"] == ""
    assert values["TRANSCRIPT_KEY_ID"] == "k1"
    assert values["LOG_LEVEL"] == "INFO"


def test_init_env_defaults_equal_settings_defaults(
    env_file: Path, clean_settings_env: pytest.MonkeyPatch
) -> None:
    assert _run(env_file).returncode == 0
    values = dict(_pairs(env_file))
    defaults = load_settings()
    compared = (
        "postgres_host",
        "postgres_port",
        "postgres_db",
        "postgres_user",
        "stt_provider",
        "stt_model",
        "local_whisper_model",
        "llm_provider",
        "llm_model",
        "llm_name_model",
        "transcript_key_id",
        "crm_base_url",
        "log_level",
    )

    for field in compared:
        assert values[field.upper()] == str(getattr(defaults, field)), field


def test_init_env_output_is_loadable_settings(
    env_file: Path, clean_settings_env: pytest.MonkeyPatch
) -> None:
    assert _run(env_file).returncode == 0
    for key, value in _pairs(env_file):
        clean_settings_env.setenv(key, value)

    settings = load_settings()

    assert settings.transcript_key is not None
    assert settings.app_dsn()
    assert settings.api_dsn()
    assert settings.admin_dsn()


def test_init_env_file_mode_600(env_file: Path) -> None:
    result = _run(env_file, umask="000")

    assert result.returncode == 0, result.stderr
    assert stat.S_IMODE(env_file.stat().st_mode) == OWNER_ONLY


def test_init_env_refuses_to_overwrite(env_file: Path) -> None:
    assert _run(env_file).returncode == 0
    original = env_file.read_bytes()

    again = _run(env_file)

    assert again.returncode == FAILURE
    assert "already exists" in again.stderr
    assert env_file.read_bytes() == original


@pytest.mark.parametrize("target_exists", [True, False])
def test_init_env_refuses_symlink(env_file: Path, target_exists: bool) -> None:
    target = env_file.parent / "target"
    if target_exists:
        target.write_text("keep\n", encoding="utf-8")
    env_file.symlink_to(target)

    result = _run(env_file)

    assert result.returncode == FAILURE
    assert "already exists" in result.stderr
    assert env_file.is_symlink()
    if target_exists:
        assert target.read_text(encoding="utf-8") == "keep\n"
    else:
        assert not target.exists()


def test_init_env_missing_example_fails(env_file: Path, tmp_path: Path) -> None:
    result = _run(env_file, example=tmp_path / "missing.example")

    assert result.returncode == FAILURE
    assert list(env_file.parent.iterdir()) == []


def test_init_env_prints_no_secrets(env_file: Path) -> None:
    result = _run(env_file)
    values = dict(_pairs(env_file))

    output = result.stdout + result.stderr
    for key in (*PASSWORD_KEYS, "TRANSCRIPT_KEY"):
        assert values[key] not in output


def test_init_env_script_is_executable() -> None:
    assert SCRIPT.is_file()
    assert os.access(SCRIPT, os.X_OK)


def test_init_env_script_uses_only_portable_tools() -> None:
    code = []
    for line in SCRIPT.read_text(encoding="utf-8").splitlines():
        stripped = line.split(" #", 1)[0].strip()
        if stripped and not stripped.startswith("#"):
            code.append(stripped)
    text = "\n".join(code)

    assert "set -euo pipefail" in text
    assert "umask 077" in text
    for forbidden in ("python", "openssl", "sed -i"):
        assert forbidden not in text


def test_env_example_lists_every_setting_with_empty_value() -> None:
    pairs = _pairs(EXAMPLE)
    keys = [key for key, _ in pairs]

    assert len(keys) == len(set(keys))
    assert {name.upper() for name in Settings.model_fields} <= set(keys)
    assert set(keys) <= {*SETTINGS_ENV_VARS, *COMPOSE_BUILD_VARS}
    assert all(value == "" for _, value in pairs)
