"""One-command start: the `secrets` service writes stable runtime env files (no `.env` needed).

Task 7.1 adds a third file: the API file holds only `API_DB_PASSWORD`, so the read-only API
container never sees the superuser password, `APP_DB_PASSWORD` or `TRANSCRIPT_KEY`.
"""

import base64
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from voxrelay import runtime_secrets
from voxrelay.runtime_secrets import (
    API_FILE_KEYS,
    APP_KEYS,
    APP_UID,
    SECRET_KEYS,
    ensure_runtime_env,
    parse_env_file,
)

PASSWORD_RE = re.compile(r"^[0-9a-f]{48}$")
KEY_BYTES = 32
OWNER_READ_ONLY = 0o400
THREE_FILES = 3
ADMIN_ONLY = ("POSTGRES_PASSWORD", "APP_DB_PASSWORD", "TRANSCRIPT_KEY")


@pytest.fixture
def admin(tmp_path: Path) -> Path:
    return tmp_path / "admin" / "runtime.env"


@pytest.fixture
def app(tmp_path: Path) -> Path:
    return tmp_path / "app" / "runtime.env"


@pytest.fixture
def api(tmp_path: Path) -> Path:
    return tmp_path / "api" / "runtime.env"


def test_creates_every_secret_with_the_expected_shape(admin: Path, app: Path, api: Path) -> None:
    assert ensure_runtime_env(admin, app, api) == (True, True, True)

    values = parse_env_file(admin)
    assert tuple(values) == SECRET_KEYS
    for key in ("POSTGRES_PASSWORD", "APP_DB_PASSWORD", "API_DB_PASSWORD"):
        assert PASSWORD_RE.match(values[key]), key
    assert len(base64.b64decode(values["TRANSCRIPT_KEY"], validate=True)) == KEY_BYTES
    assert len({values[key] for key in SECRET_KEYS}) == len(SECRET_KEYS)


def test_the_app_file_holds_only_the_app_secrets_with_the_admin_values(
    admin: Path, app: Path, api: Path
) -> None:
    ensure_runtime_env(admin, app, api)

    app_values = parse_env_file(app)
    assert tuple(app_values) == APP_KEYS == ("APP_DB_PASSWORD", "TRANSCRIPT_KEY")
    assert app_values == {key: parse_env_file(admin)[key] for key in APP_KEYS}
    admin_only = {parse_env_file(admin)[key] for key in ("POSTGRES_PASSWORD", "API_DB_PASSWORD")}
    for secret in admin_only:
        assert secret not in app.read_text(encoding="utf-8")


def test_the_api_file_holds_exactly_api_db_password_with_the_admin_value(
    admin: Path, app: Path, api: Path
) -> None:
    ensure_runtime_env(admin, app, api)

    assert API_FILE_KEYS == ("API_DB_PASSWORD",)
    api_values = parse_env_file(api)
    assert api_values == {"API_DB_PASSWORD": parse_env_file(admin)["API_DB_PASSWORD"]}
    assert tuple(api_values) == API_FILE_KEYS
    text = api.read_text(encoding="utf-8")
    for key in ADMIN_ONLY:
        assert key not in text, key
        assert parse_env_file(admin)[key] not in text, key


def test_existing_files_are_kept_byte_for_byte(admin: Path, app: Path, api: Path) -> None:
    ensure_runtime_env(admin, app, api)
    before = (admin.read_bytes(), app.read_bytes(), api.read_bytes())

    assert ensure_runtime_env(admin, app, api) == (False, False, False)
    assert (admin.read_bytes(), app.read_bytes(), api.read_bytes()) == before


def test_existing_admin_and_app_files_get_an_api_file_without_changing_either(
    admin: Path, app: Path, api: Path
) -> None:
    """Upgrade of the default project: the volumes from before Task 7.1 keep their secrets."""
    ensure_runtime_env(admin, app, api)
    expected = api.read_bytes()
    admin_before, app_before = admin.read_bytes(), app.read_bytes()
    api.chmod(0o600)
    api.unlink()
    api.parent.rmdir()

    assert ensure_runtime_env(admin, app, api) == (False, False, True)
    assert api.read_bytes() == expected
    assert (admin.read_bytes(), app.read_bytes()) == (admin_before, app_before)


def test_missing_app_file_is_derived_from_the_existing_admin_file(
    admin: Path, app: Path, api: Path
) -> None:
    ensure_runtime_env(admin, app, api)
    admin_before = admin.read_bytes()
    api_before = api.read_bytes()
    expected = app.read_bytes()
    app.chmod(0o600)
    app.unlink()

    assert ensure_runtime_env(admin, app, api) == (False, True, False)
    assert app.read_bytes() == expected
    assert (admin.read_bytes(), api.read_bytes()) == (admin_before, api_before)


def test_missing_admin_file_keeps_the_existing_app_and_api_values(
    admin: Path, app: Path, api: Path
) -> None:
    ensure_runtime_env(admin, app, api)
    app_before, api_before = app.read_bytes(), api.read_bytes()
    old_admin = parse_env_file(admin)
    admin.chmod(0o600)
    admin.unlink()

    assert ensure_runtime_env(admin, app, api) == (True, False, False)
    assert (app.read_bytes(), api.read_bytes()) == (app_before, api_before)
    rebuilt = parse_env_file(admin)
    assert tuple(rebuilt) == SECRET_KEYS
    assert {key: rebuilt[key] for key in APP_KEYS} == parse_env_file(app)
    assert {key: rebuilt[key] for key in API_FILE_KEYS} == parse_env_file(api)
    assert rebuilt["POSTGRES_PASSWORD"] != old_admin["POSTGRES_PASSWORD"]


def test_an_admin_file_without_an_app_secret_is_an_error_naming_only_the_key(
    admin: Path, app: Path, api: Path
) -> None:
    admin.parent.mkdir(parents=True)
    admin.write_text("POSTGRES_PASSWORD=hunter2hunter2\nAPP_DB_PASSWORD=x\n", encoding="utf-8")

    with pytest.raises(ValueError, match="TRANSCRIPT_KEY") as raised:
        ensure_runtime_env(admin, app, api)

    assert "hunter2" not in str(raised.value)
    assert not app.exists()


def test_an_admin_file_without_the_api_password_is_an_error_naming_only_the_key(
    admin: Path, app: Path, api: Path
) -> None:
    admin.parent.mkdir(parents=True)
    admin.write_text(
        "POSTGRES_PASSWORD=hunter2hunter2\nAPP_DB_PASSWORD=x\nTRANSCRIPT_KEY=y\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="API_DB_PASSWORD") as raised:
        ensure_runtime_env(admin, app, api)

    assert "hunter2" not in str(raised.value)
    assert not api.exists()


def test_two_fresh_volumes_get_different_secrets(tmp_path: Path) -> None:
    first, second = tmp_path / "a.env", tmp_path / "b.env"
    ensure_runtime_env(first, tmp_path / "a-app.env", tmp_path / "a-api.env")
    ensure_runtime_env(second, tmp_path / "b-app.env", tmp_path / "b-api.env")

    assert parse_env_file(first)["POSTGRES_PASSWORD"] != parse_env_file(second)["POSTGRES_PASSWORD"]
    assert parse_env_file(first)["API_DB_PASSWORD"] != parse_env_file(second)["API_DB_PASSWORD"]


def test_files_are_owner_read_only_and_leave_no_temp_files(
    admin: Path, app: Path, api: Path
) -> None:
    ensure_runtime_env(admin, app, api)

    for path in (admin, app, api):
        assert stat.S_IMODE(path.stat().st_mode) == OWNER_READ_ONLY
        assert [entry.name for entry in path.parent.iterdir()] == ["runtime.env"]


def test_a_temp_file_left_by_a_crash_does_not_block_the_next_start(
    admin: Path, app: Path, api: Path
) -> None:
    admin.parent.mkdir(parents=True)
    stale = admin.with_name(f".runtime.env.tmp.{os.getpid()}")
    stale.write_text("left by a crash", encoding="utf-8")

    assert ensure_runtime_env(admin, app, api) == (True, True, True)
    assert tuple(parse_env_file(admin)) == SECRET_KEYS


def test_root_hands_the_files_to_the_app_user(
    admin: Path, app: Path, api: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owners: list[int] = []
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fchown", lambda _fd, uid, _gid: owners.append(uid))

    ensure_runtime_env(admin, app, api)

    assert owners == [APP_UID] * THREE_FILES


def test_a_non_root_writer_does_not_chown(
    admin: Path, app: Path, api: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: object) -> None:
        raise AssertionError("chown must not run for a non-root writer")

    monkeypatch.setattr(os, "geteuid", lambda: 1000)
    monkeypatch.setattr(os, "fchown", refuse)

    ensure_runtime_env(admin, app, api)

    assert admin.is_file()
    assert app.is_file()
    assert api.is_file()


def test_losing_the_creation_race_uses_the_winners_values(
    admin: Path, app: Path, api: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    winner = "".join(f"{key}=winner-{key}\n" for key in SECRET_KEYS)
    real_link = os.link

    def racing_link(src: str | Path, dst: str | Path) -> None:
        if Path(dst) == admin:
            Path(dst).write_text(winner, encoding="utf-8")
        real_link(src, dst)

    monkeypatch.setattr(os, "link", racing_link)

    assert ensure_runtime_env(admin, app, api) == (False, True, True)
    assert admin.read_text(encoding="utf-8") == winner
    assert parse_env_file(app) == {key: f"winner-{key}" for key in APP_KEYS}
    assert parse_env_file(api) == {"API_DB_PASSWORD": "winner-API_DB_PASSWORD"}
    assert [entry.name for entry in admin.parent.iterdir()] == ["runtime.env"]


def test_parse_ignores_blank_and_comment_lines_and_keeps_equals_in_values(tmp_path: Path) -> None:
    path = tmp_path / "x.env"
    path.write_text("# c\n\nA=b==\nbroken\n", encoding="utf-8")

    assert parse_env_file(path) == {"A": "b=="}


def test_main_writes_the_configured_paths_and_never_prints_a_value(
    admin: Path,
    app: Path,
    api: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOXRELAY_SECRETS_ADMIN_FILE", str(admin))
    monkeypatch.setenv("VOXRELAY_SECRETS_APP_FILE", str(app))
    monkeypatch.setenv("VOXRELAY_SECRETS_API_FILE", str(api))

    assert runtime_secrets.main() == 0
    created = capsys.readouterr()
    assert runtime_secrets.main() == 0
    kept = capsys.readouterr()

    values = parse_env_file(admin).values()
    output = created.out + created.err + kept.out + kept.err
    assert all(value not in output for value in values)
    assert api.is_file()
    assert "admin file created" in created.err
    assert "app file created" in created.err
    assert "api file created" in created.err
    assert "admin file kept" in kept.err
    assert "app file kept" in kept.err
    assert "api file kept" in kept.err


def test_main_defaults_to_the_three_volume_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[Path, Path, Path]] = []
    monkeypatch.delenv("VOXRELAY_SECRETS_ADMIN_FILE", raising=False)
    monkeypatch.delenv("VOXRELAY_SECRETS_APP_FILE", raising=False)
    monkeypatch.delenv("VOXRELAY_SECRETS_API_FILE", raising=False)

    def record(admin_path: Path, app_path: Path, api_path: Path) -> tuple[bool, bool, bool]:
        seen.append((admin_path, app_path, api_path))
        return False, False, False

    monkeypatch.setattr(runtime_secrets, "ensure_runtime_env", record)

    assert runtime_secrets.main() == 0
    assert seen == [
        (
            Path("/run/voxrelay-secrets-admin/runtime.env"),
            Path("/run/voxrelay-secrets-app/runtime.env"),
            Path("/run/voxrelay-secrets-api/runtime.env"),
        )
    ]


def test_module_runs_as_a_script(admin: Path, app: Path, api: Path) -> None:
    env = {
        **os.environ,
        "VOXRELAY_SECRETS_ADMIN_FILE": str(admin),
        "VOXRELAY_SECRETS_APP_FILE": str(app),
        "VOXRELAY_SECRETS_API_FILE": str(api),
    }
    result = subprocess.run(
        [sys.executable, "-m", "voxrelay.runtime_secrets"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert admin.is_file()
    assert app.is_file()
    assert api.is_file()
    assert all(
        value not in result.stdout + result.stderr for value in parse_env_file(admin).values()
    )
