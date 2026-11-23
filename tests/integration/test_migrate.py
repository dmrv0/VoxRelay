"""Task 1.2: the migration runner (scratch databases are created per test by the superuser)."""

import re
import secrets
import shutil
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import pytest
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr

from tests.integration.probes import LogProbe, leaked
from tests.integration.sqlutil import Conn, column, scalar
from tests.support import REPO_ROOT
from voxrelay.config import Settings
from voxrelay.db import migrate
from voxrelay.db.migrate import MigrationError

pytestmark = pytest.mark.db

EXPECTED_VERSIONS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
CONNECT_TIMEOUT_S = 15
BAD_MIGRATION = "CREATE TABLE half_done (id int);\nSELECT 1 / 0;\n"


@pytest.fixture
def migrations_copy(tmp_path: Path) -> Path:
    target = tmp_path / "migrations"
    shutil.copytree(migrate.MIGRATIONS_DIR, target)
    return target


@pytest.fixture
def scratch_admin(settings: Settings, scratch_db: str) -> Iterator[Conn]:
    conn = psycopg.connect(settings.admin_dsn(scratch_db), autocommit=True)
    try:
        yield conn
    finally:
        conn.close()


def _applied_versions(conn: Conn) -> list[int]:
    return [int(v) for v in column(conn, "SELECT version FROM schema_migrations ORDER BY 1")]


def _table_exists(conn: Conn, name: str) -> bool:
    return scalar(conn, "SELECT to_regclass(%s) IS NOT NULL", (f"public.{name}",)) is True


def _secrets_of(settings: Settings) -> list[str]:
    values = (settings.postgres_password, settings.app_db_password, settings.api_db_password)
    return [value.get_secret_value() for value in values if value is not None]


def test_migrate_is_idempotent(settings: Settings, scratch_db: str, scratch_admin: Conn) -> None:
    first = migrate.run(settings, database=scratch_db)
    second = migrate.run(settings, database=scratch_db)

    assert first == EXPECTED_VERSIONS
    assert second == []
    assert _applied_versions(scratch_admin) == EXPECTED_VERSIONS


def test_edited_applied_migration_rejected(
    settings: Settings, scratch_db: str, migrations_copy: Path
) -> None:
    migrate.run(settings, database=scratch_db, directory=migrations_copy)
    edited = next(migrations_copy.glob("0002_*.sql"))
    original = edited.read_text(encoding="utf-8")
    edited.write_text(original + "\n-- edited after apply\n", encoding="utf-8")

    with pytest.raises(MigrationError) as excinfo:
        migrate.run(settings, database=scratch_db, directory=migrations_copy)

    message = str(excinfo.value)
    assert "0002" in message or "version 2" in message.lower()
    assert "edited after apply" not in message
    assert "CREATE TABLE" not in message


def test_failed_migration_rolls_back(
    settings: Settings, scratch_db: str, scratch_admin: Conn, migrations_copy: Path
) -> None:
    bad = next(migrations_copy.glob("0002_*.sql"))
    bad.write_text(BAD_MIGRATION, encoding="utf-8")

    with pytest.raises(MigrationError) as excinfo:
        migrate.run(settings, database=scratch_db, directory=migrations_copy)

    assert _applied_versions(scratch_admin) == [1]
    assert _table_exists(scratch_admin, "tenants")
    assert not _table_exists(scratch_admin, "half_done")
    assert not _table_exists(scratch_admin, "api_keys")
    assert not _table_exists(scratch_admin, "recordings")
    message = str(excinfo.value)
    assert "half_done" not in message
    assert "1 / 0" not in message


def test_login_roles_use_env_passwords(settings: Settings, scratch_db: str) -> None:
    migrate.run(settings, database=scratch_db)
    app_dsn = settings.app_dsn(scratch_db)
    original_app = settings.app_db_password
    api = settings.api_db_password
    assert original_app is not None
    assert api is not None

    psycopg.connect(app_dsn, connect_timeout=CONNECT_TIMEOUT_S).close()
    wrong = make_conninfo(app_dsn, password="not-the-password-" + secrets.token_hex(4))
    with pytest.raises(psycopg.OperationalError):
        psycopg.connect(wrong, connect_timeout=CONNECT_TIMEOUT_S)

    rotated = SecretStr(secrets.token_hex(16))
    try:
        with psycopg.connect(settings.admin_dsn(scratch_db), autocommit=True) as admin:
            migrate.bootstrap_roles(
                admin, database=scratch_db, app_password=rotated, api_password=api
            )
        new_dsn = make_conninfo(app_dsn, password=rotated.get_secret_value())
        psycopg.connect(new_dsn, connect_timeout=CONNECT_TIMEOUT_S).close()
        with pytest.raises(psycopg.OperationalError):
            psycopg.connect(app_dsn, connect_timeout=CONNECT_TIMEOUT_S)
    finally:
        # Roles are cluster-wide: always put the environment password back for other tests.
        with psycopg.connect(settings.admin_dsn(scratch_db), autocommit=True) as admin:
            migrate.bootstrap_roles(
                admin, database=scratch_db, app_password=original_app, api_password=api
            )
    psycopg.connect(app_dsn, connect_timeout=CONNECT_TIMEOUT_S).close()


def test_no_passwords_in_sql_files() -> None:
    files = sorted((REPO_ROOT / "migrations").glob("*.sql"))

    assert files, "migrations/*.sql must exist"
    for path in files:
        assert not re.search(r"(?i)password", path.read_text(encoding="utf-8")), path.name


def test_migrate_logs_no_secrets(
    settings: Settings,
    scratch_db: str,
    log_probe: LogProbe,
    capsys: pytest.CaptureFixture[str],
) -> None:
    migrate.run(settings, database=scratch_db)

    captured = capsys.readouterr()
    haystack = log_probe.dump() + captured.out + captured.err
    assert leaked(haystack, _secrets_of(settings)) == []


def test_concurrent_migrate_runs_serialize(
    settings: Settings, scratch_db: str, scratch_admin: Conn
) -> None:
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(migrate.run, settings, scratch_db) for _ in range(2)]
        applied = [future.result(timeout=120) for future in futures]

    assert sorted(version for result in applied for version in result) == EXPECTED_VERSIONS
    assert _applied_versions(scratch_admin) == EXPECTED_VERSIONS


def test_migrate_main_returns_zero_and_applies(
    settings: Settings,
    scratch_db: str,
    scratch_admin: Conn,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POSTGRES_DB", scratch_db)

    assert migrate.main() == 0

    assert _applied_versions(scratch_admin) == EXPECTED_VERSIONS


def test_migrate_main_returns_one_without_leaking_password(
    settings: Settings,
    scratch_db: str,
    log_probe: LogProbe,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrong = "wrong-admin-" + secrets.token_hex(8)
    monkeypatch.setenv("POSTGRES_DB", scratch_db)
    monkeypatch.setenv("POSTGRES_PASSWORD", wrong)

    assert migrate.main() == 1

    captured = capsys.readouterr()
    haystack = log_probe.dump() + captured.out + captured.err
    assert leaked(haystack, [wrong, *_secrets_of(settings)]) == []
