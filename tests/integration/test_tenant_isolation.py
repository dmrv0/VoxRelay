"""Task 1.2: RLS isolation as seen through the real runtime roles (voxrelay_app / voxrelay_api)."""

import hashlib
from uuid import UUID

import pytest
from psycopg import errors

from tests.integration.sqlutil import Conn, column, count_recordings, insert_recording, scalar
from voxrelay.db.tenancy import tenant_for_key_hash, tenant_tx

pytestmark = pytest.mark.db

INSERT_RECORDING = (
    "INSERT INTO recordings (tenant_id, external_id, file_path, recorded_at, language, channel)"
    " VALUES (%s, 'leak', 'seed/leak.wav', now(), 'tr', 'phone')"
)
RLS_SQLSTATE = "42501"
SEEDED_RECORDINGS = 2


def _seed(admin_conn: Conn) -> tuple[UUID, UUID]:
    """One recording per tenant: voxrelay/x1 and acme/x2."""
    return insert_recording(admin_conn, "demo", "x1"), insert_recording(admin_conn, "acme", "x2")


def test_tenant_cannot_read_other(admin_conn: Conn, app_conn: Conn, api_conn: Conn) -> None:
    demo_id, _ = _seed(admin_conn)

    with tenant_tx(app_conn, "acme") as conn:
        assert column(conn, "SELECT external_id FROM recordings ORDER BY 1") == ["x2"]
        assert scalar(conn, "SELECT count(*) FROM recordings WHERE id = %s", (demo_id,)) == 0
    with tenant_tx(api_conn, "acme") as conn:
        assert column(conn, "SELECT external_id FROM recordings ORDER BY 1") == ["x2"]
        assert scalar(conn, "SELECT count(*) FROM recordings WHERE id = %s", (demo_id,)) == 0


def test_tenant_sees_only_its_own_tenants_row(admin_conn: Conn, app_conn: Conn) -> None:
    assert column(admin_conn, "SELECT id FROM tenants ORDER BY id") == ["acme", "demo"]

    with tenant_tx(app_conn, "acme") as conn:
        assert column(conn, "SELECT id FROM tenants") == ["acme"]
    with tenant_tx(app_conn, "demo") as conn:
        assert column(conn, "SELECT id FROM tenants") == ["demo"]


def test_no_tenant_context_sees_nothing(admin_conn: Conn, app_conn: Conn) -> None:
    _seed(admin_conn)
    assert count_recordings(admin_conn) == SEEDED_RECORDINGS

    assert count_recordings(app_conn) == 0
    assert scalar(app_conn, "SELECT count(*) FROM tenants") == 0

    with tenant_tx(app_conn, "acme") as conn:
        assert count_recordings(conn) == 1

    assert count_recordings(app_conn) == 0
    assert scalar(app_conn, "SELECT count(*) FROM tenants") == 0


def test_with_check_blocks_other_tenant_insert(admin_conn: Conn, app_conn: Conn) -> None:
    with (
        pytest.raises(errors.InsufficientPrivilege) as inside,
        tenant_tx(app_conn, "demo") as conn,
    ):
        conn.execute(INSERT_RECORDING, ("acme",))
    assert inside.value.sqlstate == RLS_SQLSTATE

    with pytest.raises(errors.InsufficientPrivilege) as outside:
        app_conn.execute(INSERT_RECORDING, ("demo",))
    assert outside.value.sqlstate == RLS_SQLSTATE

    assert count_recordings(admin_conn) == 0


def test_own_tenant_insert_succeeds(admin_conn: Conn, app_conn: Conn) -> None:
    with tenant_tx(app_conn, "demo") as conn:
        conn.execute(INSERT_RECORDING, ("demo",))

    assert column(admin_conn, "SELECT tenant_id FROM recordings") == ["demo"]


def test_cross_tenant_fk_rejected(admin_conn: Conn) -> None:
    demo_id, acme_id = _seed(admin_conn)

    with admin_conn.transaction(force_rollback=True):
        admin_conn.execute("SET LOCAL ROLE voxrelay_owner")
        admin_conn.execute(
            "CREATE TABLE fk_probe (tenant_id text, recording_id uuid,"
            " FOREIGN KEY (tenant_id, recording_id) REFERENCES recordings (tenant_id, id))"
        )
        admin_conn.execute("INSERT INTO fk_probe VALUES ('demo', %s)", (demo_id,))
        admin_conn.execute("INSERT INTO fk_probe VALUES ('acme', %s)", (acme_id,))

        with pytest.raises(errors.ForeignKeyViolation):
            admin_conn.execute("INSERT INTO fk_probe VALUES ('acme', %s)", (demo_id,))


def test_force_rls_applies_to_owner(admin_conn: Conn) -> None:
    _seed(admin_conn)

    with admin_conn.transaction(force_rollback=True):
        admin_conn.execute("SET LOCAL ROLE voxrelay_owner")

        assert count_recordings(admin_conn) == 0
        assert scalar(admin_conn, "SELECT count(*) FROM tenants") == 0


def test_authenticate_api_key(admin_conn: Conn, api_conn: Conn) -> None:
    known = hashlib.sha256(b"synthetic-known-key").digest()  # 32 bytes, like a real key hash
    unknown = hashlib.sha256(b"synthetic-unknown-key").digest()
    admin_conn.execute(
        "INSERT INTO api_keys (tenant_id, key_hash, prefix) VALUES ('acme', %s, 'vxr_synth')",
        (known,),
    )

    assert tenant_for_key_hash(api_conn, known) == "acme"
    assert tenant_for_key_hash(api_conn, unknown) is None

    admin_conn.execute("UPDATE api_keys SET revoked_at = now() WHERE key_hash = %s", (known,))
    assert tenant_for_key_hash(api_conn, known) is None


def test_empty_tenant_setting_matches_no_rows(admin_conn: Conn) -> None:
    """A row whose tenant_id is '' must stay invisible when the setting reads '' (NULLIF)."""
    with admin_conn.transaction(force_rollback=True):
        admin_conn.execute("SET LOCAL session_replication_role = replica")  # skip FK triggers
        admin_conn.execute(INSERT_RECORDING, ("",))
        admin_conn.execute(
            "INSERT INTO api_keys (tenant_id, key_hash, prefix) VALUES ('', %s, 'vxr_empty')",
            (hashlib.sha256(b"synthetic-empty-tenant").digest(),),
        )
        admin_conn.execute("RESET session_replication_role")
        admin_conn.execute("SET LOCAL ROLE voxrelay_owner")  # FORCE RLS binds the owner too
        admin_conn.execute("SELECT set_config('app.tenant_id', '', true)")

        assert count_recordings(admin_conn) == 0
        assert scalar(admin_conn, "SELECT count(*) FROM api_keys") == 0
