"""Task 1.2 (builder): migrate details the acceptance tests leave open."""

import hashlib
import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from psycopg import errors
from psycopg.conninfo import make_conninfo
from pydantic import SecretStr

from tests.integration.sqlutil import Conn, scalar
from voxrelay.config import Settings
from voxrelay.db import migrate
from voxrelay.db.migrate import MigrationError

pytestmark = pytest.mark.db

BAD_MIGRATION = "CREATE TABLE half_done (id int);\nSELECT 1 / 0;\n"
DIVISION_BY_ZERO = "22012"


@pytest.fixture
def scratch_admin(settings: Settings, scratch_db: str) -> Iterator[Conn]:
    conn = psycopg.connect(settings.admin_dsn(scratch_db), autocommit=True)
    try:
        yield conn
    finally:
        conn.close()


def test_failed_migration_error_names_the_file_and_sqlstate_only(
    settings: Settings, scratch_db: str, tmp_path: Path
) -> None:
    directory = tmp_path / "migrations"
    shutil.copytree(migrate.MIGRATIONS_DIR, directory)
    next(directory.glob("0002_*.sql")).write_text(BAD_MIGRATION, encoding="utf-8")

    with pytest.raises(MigrationError) as excinfo:
        migrate.run(settings, database=scratch_db, directory=directory)

    assert str(excinfo.value) == f"migration 0002_api_keys.sql failed (SQLSTATE {DIVISION_BY_ZERO})"
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True


def test_schema_migrations_records_name_and_checksum(
    settings: Settings, scratch_db: str, scratch_admin: Conn
) -> None:
    migrate.run(settings, database=scratch_db)

    rows = scratch_admin.execute(
        "SELECT version, name, checksum FROM schema_migrations ORDER BY version"
    ).fetchall()

    expected = [
        (m.version, m.name, hashlib.sha256(m.path.read_bytes()).hexdigest())
        for m in migrate.discover(migrate.MIGRATIONS_DIR)
    ]
    assert rows == expected
    assert [row[1] for row in rows] == [
        "tenants",
        "api_keys",
        "recordings",
        "jobs",
        "transcripts",
        "pii",
        "masker_version",  # Task 4.4
        "masker_version_needs_mask",  # Task 4.5
        "extractions",  # Task 5.1
        "meetings",  # Task 5.2
        "meetings_unresolved_check",  # Phase 5 review
        "rate_limits",  # Task 6.1
        "crm_actions",  # Task 6.2
        "api_grants",  # Task 7.1
        "pii_types_en",  # English language pack
    ]


def test_new_functions_owned_by_voxrelay_owner_are_not_executable_by_public(
    admin_conn: Conn,
) -> None:
    with admin_conn.transaction(force_rollback=True):
        admin_conn.execute("SET LOCAL ROLE voxrelay_owner")
        admin_conn.execute("CREATE FUNCTION probe_fn() RETURNS int LANGUAGE sql AS 'SELECT 1'")

        public_can_execute = scalar(
            admin_conn,
            "SELECT EXISTS (SELECT 1 FROM pg_proc AS p, aclexplode(p.proacl) AS a"
            " WHERE p.proname = 'probe_fn' AND a.grantee = 0 AND a.privilege_type = 'EXECUTE')",
        )
        has_acl = scalar(
            admin_conn, "SELECT proacl IS NOT NULL FROM pg_proc WHERE proname = 'probe_fn'"
        )

    assert public_can_execute is False
    assert has_acl is True


def test_login_roles_hold_scram_verifiers_not_plaintext(
    settings: Settings, scratch_db: str, scratch_admin: Conn
) -> None:
    migrate.run(settings, database=scratch_db)

    verifiers = scratch_admin.execute(
        "SELECT rolname, rolpassword FROM pg_authid"
        " WHERE rolname IN ('voxrelay_app', 'voxrelay_api')"
    ).fetchall()

    assert {name for name, _ in verifiers} == {"voxrelay_app", "voxrelay_api"}
    for _, verifier in verifiers:
        assert str(verifier).startswith("SCRAM-SHA-256$")
    for password in (settings.app_db_password, settings.api_db_password):
        assert password is not None
        assert password.get_secret_value() not in json.dumps([str(v) for _, v in verifiers])


def _public_database_privileges(conn: Conn) -> list[str]:
    rows = conn.execute(
        "SELECT a.privilege_type FROM pg_database AS d, aclexplode(d.datacl) AS a"
        " WHERE d.datname = current_database() AND a.grantee = 0 ORDER BY 1"
    ).fetchall()
    return [str(row[0]) for row in rows]


def test_public_cannot_connect_or_create_temp_tables_but_runtime_roles_can_connect(
    settings: Settings, scratch_db: str, scratch_admin: Conn
) -> None:
    migrate.run(settings, database=scratch_db)

    assert _public_database_privileges(scratch_admin) == []
    for role in ("voxrelay_app", "voxrelay_api"):
        assert scalar(
            scratch_admin,
            "SELECT has_database_privilege(%s, current_database(), 'CONNECT')",
            (role,),
        )
        assert not scalar(
            scratch_admin,
            "SELECT has_database_privilege(%s, current_database(), 'TEMPORARY')",
            (role,),
        )


def test_edit_between_discovery_and_apply_is_rejected(
    settings: Settings, scratch_db: str, scratch_admin: Conn, tmp_path: Path
) -> None:
    directory = tmp_path / "migrations"
    shutil.copytree(migrate.MIGRATIONS_DIR, directory)
    app, api = settings.app_db_password, settings.api_db_password
    assert app is not None
    assert api is not None
    migrate.bootstrap_roles(scratch_admin, database=scratch_db, app_password=app, api_password=api)
    discovered = migrate.discover(directory)
    first = directory / discovered[0].path.name
    first.write_text(first.read_text(encoding="utf-8") + "\n-- sneaked in\n", encoding="utf-8")

    with pytest.raises(MigrationError, match="0001"):
        migrate.apply_pending(scratch_admin, discovered)

    assert scalar(scratch_admin, "SELECT count(*) FROM schema_migrations") == 0


def test_bootstrap_is_all_or_nothing(
    settings: Settings, scratch_db: str, scratch_admin: Conn
) -> None:
    migrate.run(settings, database=scratch_db)
    original, api = settings.app_db_password, settings.api_db_password
    assert original is not None
    assert api is not None
    rotated = SecretStr("rotated-" + original.get_secret_value())
    app_dsn = settings.app_dsn(scratch_db)

    try:
        with pytest.raises(errors.InvalidCatalogName):
            migrate.bootstrap_roles(
                scratch_admin, database="no_such_database", app_password=rotated, api_password=api
            )
        psycopg.connect(app_dsn, connect_timeout=15).close()  # old password still valid
        with pytest.raises(psycopg.OperationalError):
            psycopg.connect(
                make_conninfo(app_dsn, password=rotated.get_secret_value()), connect_timeout=15
            )
    finally:
        migrate.bootstrap_roles(
            scratch_admin, database=scratch_db, app_password=original, api_password=api
        )


def test_role_created_by_a_concurrent_run_is_tolerated(
    settings: Settings,
    scratch_db: str,
    scratch_admin: Conn,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migrate.run(settings, database=scratch_db)
    app, api = settings.app_db_password, settings.api_db_password
    assert app is not None
    assert api is not None
    # The roles exist, but the existence check claims otherwise: another database's `migrate`
    # created them between our check and our CREATE ROLE.
    monkeypatch.setattr(migrate, "_role_exists", lambda conn, role: False)

    migrate.bootstrap_roles(scratch_admin, database=scratch_db, app_password=app, api_password=api)

    flags = scratch_admin.execute(
        "SELECT rolname, rolcanlogin, rolbypassrls FROM pg_roles"
        " WHERE rolname IN ('voxrelay_api', 'voxrelay_app', 'voxrelay_definer', 'voxrelay_owner')"
        " ORDER BY 1"
    ).fetchall()
    assert flags == [
        ("voxrelay_api", True, False),
        ("voxrelay_app", True, False),
        ("voxrelay_definer", False, True),
        ("voxrelay_owner", False, False),
    ]
