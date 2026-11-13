"""Plain-SQL migration runner (`python -m voxrelay.db.migrate`).

Design (docs/tasks/12-tenant-schema.md):
- Migrations are numbered files `NNNN_name.sql` in `migrations/`. Each one runs in its own
  transaction as `voxrelay_owner` (`SET LOCAL ROLE`), so the owner role owns every object and
  `FORCE ROW LEVEL SECURITY` is meaningful. The superuser only bootstraps roles and switches role.
- Roles with passwords are created here, never in `.sql`: the password is turned into a SCRAM
  verifier on the client (`PQencryptPasswordConn`), so the plaintext never reaches the server.
- Applied files are checksummed; editing one afterwards is an error. A session advisory lock
  serialises concurrent runs.
- Logs and error messages carry versions, file names and SQLSTATE codes only: never SQL text,
  server error text or passwords.
"""

import hashlib
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import psycopg
from psycopg import errors, sql
from psycopg.rows import TupleRow
from pydantic import SecretStr, ValidationError

from voxrelay.config import ConfigError, Settings, load_settings
from voxrelay.db.connect import connect
from voxrelay.logging import configure_logging, get_logger

MIGRATIONS_DIR: Final = Path(__file__).resolve().parents[3] / "migrations"

OWNER_ROLE: Final = "voxrelay_owner"
DEFINER_ROLE: Final = "voxrelay_definer"
APP_ROLE: Final = "voxrelay_app"
API_ROLE: Final = "voxrelay_api"

# "vxrlymig" as a bigint: the key of the session advisory lock that serialises migrate runs.
LOCK_KEY: Final = 0x7678726C796D6967

# A runtime session that sits idle inside a transaction this long is ended by the server. A client
# frozen between a heartbeat `UPDATE` and its `COMMIT` would otherwise keep the job's row lock for
# ever and `FOR UPDATE SKIP LOCKED` would skip the job (R10). Far above any legitimate pause
# between two statements of a short transaction (network calls never run inside one).
IDLE_IN_TRANSACTION_TIMEOUT: Final = "30s"

_NAME_RE: Final = re.compile(r"(\d{4})_([a-z0-9_]+)\.sql")
_ROLE_LIMITS: Final = sql.SQL("NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION")
_SCRAM: Final = b"scram-sha-256"

_CREATE_SCHEMA_MIGRATIONS: Final = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version integer PRIMARY KEY,
    name text NOT NULL,
    checksum text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""

# Named explicitly: under `python -m` __name__ is "__main__", which would leave the `voxrelay` tree.
log = get_logger("voxrelay.db.migrate")


class MigrationError(Exception):
    """A migration is malformed, was edited after it ran, or failed. Never carries SQL text."""


@dataclass(frozen=True)
class Migration:
    """One migration file: `version` and `name` come from `NNNN_name.sql`."""

    version: int
    name: str
    path: Path
    checksum: str  # sha256 hex of the file bytes


def discover(directory: Path) -> list[Migration]:
    """List `directory/*.sql` as migrations sorted by version.

    Every `.sql` file must be named `NNNN_lower_snake.sql` and versions must be unique. A missing
    directory or one without any `.sql` file is an error: "nothing to apply" must never be the
    silent result of a packaging mistake.
    """
    if not directory.is_dir():
        raise MigrationError("migrations directory missing")
    found: dict[int, Migration] = {}
    for path in directory.glob("*.sql"):
        match = _NAME_RE.fullmatch(path.name)
        if match is None:
            raise MigrationError(f"bad migration file name: {path.name}")
        version = int(match.group(1))
        if version in found:
            raise MigrationError(f"duplicate migration version {version:04d}")
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        found[version] = Migration(version, match.group(2), path, checksum)
    if not found:
        raise MigrationError("no migrations found")
    return [found[version] for version in sorted(found)]


def _role_exists(conn: psycopg.Connection[TupleRow], role: str) -> bool:
    return conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone() is not None


def _ensure_role(
    conn: psycopg.Connection[TupleRow], role: str, *, login: bool, bypassrls: bool
) -> None:
    """Create the role if missing, then force its attributes (self-healing, idempotent).

    Roles are cluster-wide while the advisory lock is per database, so another database's
    `migrate` may create the role between the check and the CREATE; that is tolerated (the
    failed CREATE runs in a savepoint so it cannot abort the caller's transaction).
    """
    if not _role_exists(conn, role):
        try:
            with conn.transaction():
                conn.execute(sql.SQL("CREATE ROLE {}").format(sql.Identifier(role)))
        except (errors.DuplicateObject, errors.UniqueViolation):
            pass
    options = sql.SQL(" ").join(
        [
            sql.SQL("LOGIN" if login else "NOLOGIN"),
            sql.SQL("BYPASSRLS" if bypassrls else "NOBYPASSRLS"),
            _ROLE_LIMITS,
        ]
    )
    conn.execute(sql.SQL("ALTER ROLE {} WITH {}").format(sql.Identifier(role), options))


def _set_password(conn: psycopg.Connection[TupleRow], role: str, password: SecretStr) -> None:
    """Store a client-computed SCRAM-SHA-256 verifier; the plaintext never leaves this process."""
    verifier = conn.pgconn.encrypt_password(
        password.get_secret_value().encode(), role.encode(), _SCRAM
    )
    conn.execute(
        sql.SQL("ALTER ROLE {} PASSWORD {}").format(
            sql.Identifier(role), sql.Literal(verifier.decode("ascii"))
        )
    )


def _set_session_limits(conn: psycopg.Connection[TupleRow], role: str) -> None:
    """Role-level default `idle_in_transaction_session_timeout` for a login role (idempotent)."""
    conn.execute(
        sql.SQL("ALTER ROLE {} SET idle_in_transaction_session_timeout = {}").format(
            sql.Identifier(role), sql.Literal(IDLE_IN_TRANSACTION_TIMEOUT)
        )
    )


def bootstrap_roles(
    conn: psycopg.Connection[TupleRow],
    *,
    database: str,
    app_password: SecretStr,
    api_password: SecretStr,
) -> None:
    """Create or update the four roles, the login roles' session limits and the schema-level grants.

    Needs a superuser.

    All-or-nothing (one transaction). Safe to run on every start; running it again with a new
    password rotates that password.
    """
    with conn.transaction():
        _ensure_role(conn, OWNER_ROLE, login=False, bypassrls=False)
        _ensure_role(conn, DEFINER_ROLE, login=False, bypassrls=True)
        _ensure_role(conn, APP_ROLE, login=True, bypassrls=False)
        _ensure_role(conn, API_ROLE, login=True, bypassrls=False)
        _set_password(conn, APP_ROLE, app_password)
        _set_password(conn, API_ROLE, api_password)
        _set_session_limits(conn, APP_ROLE)
        _set_session_limits(conn, API_ROLE)
        _grant_privileges(conn, database)


def _grant_privileges(conn: psycopg.Connection[TupleRow], database: str) -> None:
    """Memberships and grants that every migration relies on (idempotent)."""
    # The owner needs membership (SET, no INHERIT) only so `ALTER FUNCTION ... OWNER TO
    # voxrelay_definer` is allowed. Runtime roles are members of neither privileged role.
    conn.execute("GRANT voxrelay_definer TO voxrelay_owner WITH INHERIT FALSE")
    target = sql.Identifier(database)
    # PUBLIC may neither connect nor create temp tables; only the two login roles may connect.
    conn.execute(sql.SQL("REVOKE CONNECT, TEMPORARY ON DATABASE {} FROM PUBLIC").format(target))
    conn.execute(
        sql.SQL("GRANT CONNECT ON DATABASE {} TO voxrelay_app, voxrelay_api").format(target)
    )
    conn.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
    conn.execute(
        "GRANT USAGE ON SCHEMA public"
        " TO voxrelay_owner, voxrelay_definer, voxrelay_app, voxrelay_api"
    )
    # CREATE for the definer: `ALTER FUNCTION ... OWNER TO` requires it on the new owner.
    conn.execute("GRANT CREATE ON SCHEMA public TO voxrelay_owner, voxrelay_definer")
    conn.execute(
        "ALTER DEFAULT PRIVILEGES FOR ROLE voxrelay_owner REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC"
    )


def _failure(migration: Migration, exc: psycopg.Error) -> MigrationError:
    """Describe a failed migration by file and SQLSTATE only (server text can hold data)."""
    return MigrationError(f"migration {migration.path.name} failed (SQLSTATE {exc.sqlstate})")


def _applied_checksums(conn: psycopg.Connection[TupleRow]) -> dict[int, str]:
    rows = conn.execute("SELECT version, checksum FROM schema_migrations").fetchall()
    return {int(version): str(checksum) for version, checksum in rows}


def _apply_one(conn: psycopg.Connection[TupleRow], migration: Migration) -> None:
    """Run one file as `voxrelay_owner` and record it, in a single transaction.

    The bytes executed are re-hashed first, so the recorded checksum is always that of the SQL
    that actually ran (the file may have changed since `discover`).
    """
    sql_bytes = migration.path.read_bytes()
    if hashlib.sha256(sql_bytes).hexdigest() != migration.checksum:
        raise MigrationError(f"migration {migration.path.name} changed while running")
    try:
        with conn.transaction():
            conn.execute("SET LOCAL ROLE voxrelay_owner")
            conn.execute(sql_bytes)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (%s, %s, %s)",
                (migration.version, migration.name, migration.checksum),
            )
    except psycopg.Error as exc:
        raise _failure(migration, exc) from None


def apply_pending(conn: psycopg.Connection[TupleRow], migrations: Sequence[Migration]) -> list[int]:
    """Apply, in order, every migration not yet recorded; return the versions applied.

    Each file runs in its own transaction as `voxrelay_owner`. A file whose checksum differs from
    the recorded one raises `MigrationError` before anything new is applied.
    """
    with conn.transaction():
        conn.execute("SET LOCAL ROLE voxrelay_owner")
        conn.execute(_CREATE_SCHEMA_MIGRATIONS)
    applied = _applied_checksums(conn)
    for migration in migrations:
        recorded = applied.get(migration.version)
        if recorded is not None and recorded != migration.checksum:
            raise MigrationError(f"migration {migration.path.name} was edited after it was applied")
    done: list[int] = []
    for migration in migrations:
        if migration.version in applied:
            continue
        _apply_one(conn, migration)
        log.info("migrate.applied", extra={"version": migration.version})
        done.append(migration.version)
    return done


def _required(password: SecretStr | None, variable: str) -> SecretStr:
    if password is None:
        raise ConfigError(f"{variable} is not set")
    return password


def run(
    settings: Settings, database: str | None = None, directory: Path = MIGRATIONS_DIR
) -> list[int]:
    """Bootstrap roles and apply pending migrations to `database` (default: `POSTGRES_DB`).

    Takes a session advisory lock first, so concurrent runs serialise; the loser finds nothing
    left to do. Returns the versions applied by this call.
    """
    target = database or settings.postgres_db
    app_password = _required(settings.app_db_password, "APP_DB_PASSWORD")
    api_password = _required(settings.api_db_password, "API_DB_PASSWORD")
    migrations = discover(directory)
    with connect(settings.admin_dsn(target)) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (LOCK_KEY,))  # released when conn closes
        bootstrap_roles(conn, database=target, app_password=app_password, api_password=api_password)
        return apply_pending(conn, migrations)


def main() -> int:
    """CLI entry point: 0 when the database is up to date, 1 on any failure (no secrets logged)."""
    configure_logging()
    try:
        settings = load_settings()
        configure_logging(settings.log_level)
        run(settings)
    except (ConfigError, ValidationError, MigrationError, psycopg.Error) as exc:
        log.error("migrate.failed", extra={"error_class": type(exc).__name__})
        return 1
    log.info("migrate.completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
