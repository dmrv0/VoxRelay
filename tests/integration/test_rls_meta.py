"""Task 1.2: meta-tests that fail when a table, role or function weakens tenant isolation."""

from typing import LiteralString

import pytest
from psycopg import errors, sql

from tests.integration.meta import (
    find_fks_missing_tenant_id,
    find_unprotected_tables,
    public_tables,
    tenant_tables,
)
from tests.integration.sqlutil import Conn, column, scalar

pytestmark = pytest.mark.db

_SETTING = "NULLIF(current_setting('app.tenant_id', true), '')"
_RAW_SETTING = "current_setting('app.tenant_id', true)"
GOOD_POLICY = f"USING (tenant_id = {_SETTING}) WITH CHECK (tenant_id = {_SETTING})"
USING_ONLY_POLICY = f"USING (tenant_id = {_SETTING})"
NO_NULLIF_POLICY = f"USING (tenant_id = {_RAW_SETTING}) WITH CHECK (tenant_id = {_RAW_SETTING})"
PERMISSIVE_POLICY = "USING (true) WITH CHECK (true)"
EXTRA_PERMISSIVE_POLICY = "USING (true)"
USING_TRUE_CHECK_SCOPED_POLICY = f"USING (true) WITH CHECK (tenant_id = {_SETTING})"

NON_TENANT_TABLES = {"tenants", "schema_migrations", "rate_limits"}
ALLOWED_DEFINER = {"authenticate_api_key", "claim_next_job"}
# Who may EXECUTE each definer function: the API may authenticate keys but must never claim jobs.
EXPECTED_EXECUTE_GRANTEES = {
    "authenticate_api_key": {"voxrelay_app", "voxrelay_api"},
    "claim_next_job": {"voxrelay_app"},
}
RUNTIME_ROLES = ("voxrelay_app", "voxrelay_api")
PRIVILEGED_ROLES = ("voxrelay_owner", "voxrelay_definer")

DENIED_FOR_APP: tuple[LiteralString, ...] = (
    "CREATE TABLE probe_app (id int)",
    "INSERT INTO tenants (id, name) VALUES ('zz', 'zz')",
    "SELECT count(*) FROM api_keys",
    "SELECT count(*) FROM schema_migrations",
    "UPDATE recordings SET language = 'en'",
    "DELETE FROM recordings",
)
DENIED_FOR_API: tuple[LiteralString, ...] = (
    "CREATE TABLE probe_api (id int)",
    "SELECT count(*) FROM api_keys",
    "SELECT count(*) FROM schema_migrations",
    "INSERT INTO recordings (tenant_id, external_id, file_path, recorded_at, language, channel)"
    " VALUES ('demo', 'z', 'z', now(), 'tr', 'phone')",
)


def test_every_tenant_row_has_tenant_id(admin_conn: Conn) -> None:
    tables = set(public_tables(admin_conn))
    assert {"tenants", "schema_migrations", "api_keys", "recordings"} <= tables

    for table in sorted(tables - NON_TENANT_TABLES):
        row = admin_conn.execute(
            "SELECT data_type, is_nullable FROM information_schema.columns"
            " WHERE table_schema = 'public' AND table_name = %s AND column_name = 'tenant_id'",
            (table,),
        ).fetchone()
        assert row == ("text", "NO"), f"{table} must have tenant_id text NOT NULL"


def test_rls_meta_every_tenant_table(admin_conn: Conn) -> None:
    assert {"api_keys", "recordings"} <= set(tenant_tables(admin_conn))

    assert find_unprotected_tables(admin_conn) == []

    for table in ("tenants", *tenant_tables(admin_conn)):
        flags = admin_conn.execute(
            "SELECT relrowsecurity, relforcerowsecurity FROM pg_class"
            " WHERE oid = ('public.' || quote_ident(%s))::regclass",
            (table,),
        ).fetchone()
        assert flags == (True, True), f"{table}: RLS must be enabled and forced"
        policies = admin_conn.execute(
            "SELECT qual, with_check FROM pg_policies"
            " WHERE schemaname = 'public' AND tablename = %s",
            (table,),
        ).fetchall()
        assert any(
            qual and check and "app.tenant_id" in qual and "app.tenant_id" in check
            for qual, check in policies
        ), f"{table}: needs a policy with USING and WITH CHECK on app.tenant_id"
        assert all("nullif" in f"{qual}{check}".lower() for qual, check in policies), (
            f"{table}: policies must wrap the setting in NULLIF(..., '')"
        )


def test_meta_detects_unprotected_table(admin_conn: Conn) -> None:
    with admin_conn.transaction(force_rollback=True):
        admin_conn.execute("CREATE TABLE tmp_leak (tenant_id text)")

        assert find_unprotected_tables(admin_conn) == ["tmp_leak"]

    assert "tmp_leak" not in public_tables(admin_conn)


def _create_probe_table(
    conn: Conn, name: str, *, enable: bool, force: bool, policy: str | tuple[str, ...] | None
) -> None:
    table = sql.Identifier(name)
    conn.execute(sql.SQL("CREATE TABLE {} (tenant_id text)").format(table))
    if enable:
        conn.execute(sql.SQL("ALTER TABLE {} ENABLE ROW LEVEL SECURITY").format(table))
    if force:
        conn.execute(sql.SQL("ALTER TABLE {} FORCE ROW LEVEL SECURITY").format(table))
    policies = (policy,) if isinstance(policy, str) else (policy or ())
    for number, definition in enumerate(policies):
        conn.execute(
            sql.SQL("CREATE POLICY {} ON {} ").format(sql.Identifier(f"p{number}"), table)
            + sql.SQL(definition)
        )


def test_meta_detects_weak_policies_and_accepts_good_ones(admin_conn: Conn) -> None:
    cases: dict[str, tuple[bool, bool, str | tuple[str, ...] | None]] = {
        "tmp_ok": (True, True, GOOD_POLICY),
        "tmp_enabled_only": (True, False, None),
        "tmp_no_policy": (True, True, None),
        "tmp_not_forced": (True, False, GOOD_POLICY),
        "tmp_using_only": (True, True, USING_ONLY_POLICY),
        "tmp_permissive": (True, True, PERMISSIVE_POLICY),
        "tmp_no_nullif": (True, True, NO_NULLIF_POLICY),
        "tmp_extra_permissive": (True, True, (GOOD_POLICY, EXTRA_PERMISSIVE_POLICY)),
        "tmp_using_true_check_scoped": (True, True, USING_TRUE_CHECK_SCOPED_POLICY),
    }
    with admin_conn.transaction(force_rollback=True):
        for name, (enable, force, policy) in cases.items():
            _create_probe_table(admin_conn, name, enable=enable, force=force, policy=policy)

        assert find_unprotected_tables(admin_conn) == [
            "tmp_enabled_only",
            "tmp_extra_permissive",
            "tmp_no_nullif",
            "tmp_no_policy",
            "tmp_not_forced",
            "tmp_permissive",
            "tmp_using_only",
            "tmp_using_true_check_scoped",
        ]


def test_security_definer_functions_allow_listed(admin_conn: Conn) -> None:
    rows = admin_conn.execute(
        "SELECT p.proname, pg_get_userbyid(p.proowner), p.proconfig,"
        "  p.proacl IS NOT NULL AND NOT EXISTS ("
        "    SELECT 1 FROM aclexplode(p.proacl) AS a"
        "    WHERE a.grantee = 0 AND a.privilege_type = 'EXECUTE'),"
        "  has_function_privilege('voxrelay_app', p.oid, 'EXECUTE'),"
        "  has_function_privilege('voxrelay_api', p.oid, 'EXECUTE')"
        " FROM pg_proc AS p JOIN pg_namespace AS n ON n.oid = p.pronamespace"
        " WHERE p.prosecdef AND n.nspname NOT IN ('pg_catalog', 'information_schema')"
    ).fetchall()

    assert {row[0] for row in rows} == ALLOWED_DEFINER
    for name, owner, config, no_public_execute, app_can, api_can in rows:
        assert owner == "voxrelay_definer", name
        assert config
        assert any(entry.startswith("search_path=") for entry in config), name
        search_path = next(entry for entry in config if entry.startswith("search_path="))
        assert search_path.startswith("search_path=pg_catalog"), name
        assert search_path.endswith("pg_temp"), f"{name}: pg_temp must be searched last"
        assert no_public_execute is True, f"{name}: PUBLIC must not have EXECUTE"
        grantees = {
            role for role, can in (("voxrelay_app", app_can), ("voxrelay_api", api_can)) if can
        }
        assert grantees == EXPECTED_EXECUTE_GRANTEES[name], name


def test_app_role_not_owner_no_bypassrls(admin_conn: Conn) -> None:
    for role in RUNTIME_ROLES:
        flags = admin_conn.execute(
            "SELECT rolsuper, rolbypassrls, rolcreaterole, rolcreatedb, rolcanlogin"
            " FROM pg_roles WHERE rolname = %s",
            (role,),
        ).fetchone()
        assert flags == (False, False, False, False, True), role
        owned_relations = scalar(
            admin_conn, "SELECT count(*) FROM pg_class WHERE relowner = %s::regrole", (role,)
        )
        owned_functions = scalar(
            admin_conn, "SELECT count(*) FROM pg_proc WHERE proowner = %s::regrole", (role,)
        )
        assert owned_relations == 0, role
        assert owned_functions == 0, role
        for privileged in PRIVILEGED_ROLES:
            member = scalar(admin_conn, "SELECT pg_has_role(%s, %s, 'MEMBER')", (role, privileged))
            assert member is False, f"{role} must not be a member of {privileged}"

    # voxrelay_owner owns the schema but is not a superuser (so FORCE RLS binds it);
    # voxrelay_definer bypasses RLS on purpose; neither can log in.
    owner = admin_conn.execute(
        "SELECT rolcanlogin, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = 'voxrelay_owner'"
    ).fetchone()
    definer = admin_conn.execute(
        "SELECT rolcanlogin, rolsuper, rolbypassrls FROM pg_roles"
        " WHERE rolname = 'voxrelay_definer'"
    ).fetchone()
    assert owner == (False, False, False)
    assert definer == (False, False, True)
    table_owners = column(
        admin_conn,
        "SELECT DISTINCT pg_get_userbyid(c.relowner) FROM pg_class AS c"
        " JOIN pg_namespace AS n ON n.oid = c.relnamespace"
        " WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p')",
    )
    assert table_owners == ["voxrelay_owner"]


def test_tenant_fks_include_tenant_id(admin_conn: Conn) -> None:
    assert find_fks_missing_tenant_id(admin_conn) == []


def test_meta_detects_fk_without_tenant_id(admin_conn: Conn) -> None:
    with admin_conn.transaction(force_rollback=True):
        admin_conn.execute(
            "CREATE TABLE tmp_bad_child (tenant_id text, recording_id uuid,"
            " CONSTRAINT tmp_bad_fk FOREIGN KEY (recording_id) REFERENCES recordings (id))"
        )

        assert find_fks_missing_tenant_id(admin_conn) == ["tmp_bad_fk"]


def test_runtime_roles_privileges(app_conn: Conn, api_conn: Conn) -> None:
    for connection, statements in ((app_conn, DENIED_FOR_APP), (api_conn, DENIED_FOR_API)):
        for statement in statements:
            with pytest.raises(errors.InsufficientPrivilege):
                connection.execute(statement)
