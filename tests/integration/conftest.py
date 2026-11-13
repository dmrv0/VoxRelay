"""Integration fixtures: a throw-away migrated database plus real logins for every role.

Connection settings come from the environment (POSTGRES_HOST/PORT/DB/USER/PASSWORD,
APP_DB_PASSWORD, API_DB_PASSWORD) through `voxrelay.config`; nothing is hardcoded here.

Design (see docs/tasks/12-tenant-schema.md):
- `test_database` (session): drop+create `<POSTGRES_DB>_test`, migrate it once. Left in place
  afterwards for inspection.
- `clean_db` (function): truncate every table that has a `tenant_id` column (discovered from the
  catalog, so new tables are covered automatically) and delete non-seed tenants.
- `admin_conn` seeds fixtures and reads the catalog (superuser, bypasses RLS by design);
  `app_conn` / `api_conn` are real logins as `voxrelay_app` / `voxrelay_api` used for assertions.
- `voxrelay.db.*` is imported lazily so the Task 1.1 smoke test does not depend on Task 1.2 code.
"""

import contextlib
import importlib
import logging
import uuid
from collections.abc import Callable, Iterator

import psycopg
import pytest
from psycopg import sql

from tests.integration.meta import tenant_tables
from tests.integration.probes import LogProbe
from tests.integration.sqlutil import Conn
from voxrelay.config import Settings, load_settings

CONNECT_TIMEOUT_S = 15
SEED_TENANTS = ("demo", "acme")


def _connect(dsn: str) -> Conn:
    return psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S)


def _recreate_database(settings: Settings, name: str) -> None:
    with _connect(settings.admin_dsn("postgres")) as conn:
        conn.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


def _drop_database(settings: Settings, name: str) -> None:
    with _connect(settings.admin_dsn("postgres")) as conn:
        conn.execute(
            sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
        )


@pytest.fixture(scope="session")
def settings() -> Settings:
    return load_settings()


@pytest.fixture(scope="session")
def test_database(settings: Settings) -> str:
    # Imported by name at call time so Task 1.1 tests do not depend on Task 1.2 code.
    migrate = importlib.import_module("voxrelay.db.migrate")
    name = f"{settings.postgres_db}_test"
    _recreate_database(settings, name)
    migrate.run(settings, database=name)
    return name


@pytest.fixture
def clean_db(settings: Settings, test_database: str) -> None:
    with _connect(settings.admin_dsn(test_database)) as conn:
        tables = tenant_tables(conn)
        if tables:
            identifiers = sql.SQL(", ").join(sql.Identifier(table) for table in tables)
            conn.execute(sql.SQL("TRUNCATE {} RESTART IDENTITY CASCADE").format(identifiers))
        conn.execute("DELETE FROM tenants WHERE id <> ALL(%s)", (list(SEED_TENANTS),))


@pytest.fixture
def admin_conn(settings: Settings, test_database: str, clean_db: None) -> Iterator[Conn]:
    conn = _connect(settings.admin_dsn(test_database))
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def app_conn(settings: Settings, test_database: str, clean_db: None) -> Iterator[Conn]:
    conn = _connect(settings.app_dsn(test_database))
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def api_conn(settings: Settings, test_database: str, clean_db: None) -> Iterator[Conn]:
    conn = _connect(settings.api_dsn(test_database))
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def connect_app(
    settings: Settings, test_database: str, clean_db: None
) -> Iterator[Callable[[], Conn]]:
    """Task 2.1: factory of fresh `voxrelay_app` connections (threads, workers, heartbeats).

    Every connection the factory hands out is closed at teardown, so a test that forgets one
    cannot leak a session into the next test.
    """
    opened: list[Conn] = []

    def factory() -> Conn:
        conn = _connect(settings.app_dsn(test_database))
        opened.append(conn)
        return conn

    yield factory
    for conn in opened:
        with contextlib.suppress(psycopg.Error):
            conn.close()


@pytest.fixture
def connect_admin(
    settings: Settings, test_database: str, clean_db: None
) -> Iterator[Callable[[], Conn]]:
    """Task 2.1: factory of fresh superuser connections (one per thread that needs to poke rows)."""
    opened: list[Conn] = []

    def factory() -> Conn:
        conn = _connect(settings.admin_dsn(test_database))
        opened.append(conn)
        return conn

    yield factory
    for conn in opened:
        with contextlib.suppress(psycopg.Error):
            conn.close()


@pytest.fixture
def scratch_db(settings: Settings) -> Iterator[str]:
    """An empty, un-migrated database that only this test uses (migration tests)."""
    name = f"{settings.postgres_db}_scratch_{uuid.uuid4().hex[:8]}"
    _recreate_database(settings, name)
    try:
        yield name
    finally:
        _drop_database(settings, name)


@pytest.fixture
def cli_env(monkeypatch: pytest.MonkeyPatch, test_database: str, clean_db: None) -> str:
    """Point the CLI (which reads env via load_settings) at the migrated, cleaned test DB."""
    monkeypatch.setenv("POSTGRES_DB", test_database)
    return test_database


@pytest.fixture
def log_probe() -> Iterator[LogProbe]:
    """Record every `demo.*` log record (any level) emitted during the test."""
    logger = logging.getLogger("voxrelay")
    probe = LogProbe()
    previous_level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(probe)
    try:
        yield probe
    finally:
        logger.removeHandler(probe)
        logger.setLevel(previous_level)
