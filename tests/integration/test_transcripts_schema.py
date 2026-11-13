"""Task 3.1: the `transcripts` table (tenant column, forced RLS, composite FK, grants)."""

from typing import Any, LiteralString

import pytest
from psycopg import errors

from tests.integration.meta import (
    find_fks_missing_tenant_id,
    find_unprotected_tables,
    tenant_tables,
)
from tests.integration.sqlutil import Conn, insert_recording, scalar
from tests.integration.transcribe_fixtures import insert_transcript
from voxrelay.db.tenancy import tenant_tx

pytestmark = pytest.mark.db


def test_transcripts_table_protected(admin_conn: Conn) -> None:
    assert "transcripts" in tenant_tables(admin_conn)
    assert find_unprotected_tables(admin_conn) == []
    assert find_fks_missing_tenant_id(admin_conn) == []


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"raw_nonce": bytes(11)}, id="short-nonce"),
        pytest.param({"raw_ciphertext": bytes(15)}, id="short-ciphertext"),
        pytest.param({"key_id": "k 1"}, id="key-id-with-space"),
        pytest.param({"provider": "Groq!"}, id="provider-charset"),
        pytest.param({"duration_s": -1.0}, id="negative-duration"),
        pytest.param({"duration_s": float("nan")}, id="nan-duration"),
        pytest.param({"masked_text": "synthetic"}, id="masked-text-without-time"),
    ],
)
def test_transcripts_constraints(admin_conn: Conn, override: dict[str, Any]) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")

    with pytest.raises(errors.CheckViolation):
        insert_transcript(admin_conn, "demo", recording, **override)

    assert scalar(admin_conn, "SELECT count(*) FROM transcripts") == 0


def test_transcripts_one_row_per_recording(admin_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", recording)

    with pytest.raises(errors.UniqueViolation):
        insert_transcript(admin_conn, "demo", recording)


def test_cross_tenant_fk_rejected_for_transcripts(admin_conn: Conn) -> None:
    demo_recording = insert_recording(admin_conn, "demo", "call_001")

    with pytest.raises(errors.ForeignKeyViolation):
        insert_transcript(admin_conn, "acme", demo_recording)


def test_transcripts_rls_isolation(admin_conn: Conn, app_conn: Conn) -> None:
    demo = insert_recording(admin_conn, "demo", "call_001")
    acme = insert_recording(admin_conn, "acme", "call_001")
    insert_transcript(admin_conn, "demo", demo)
    insert_transcript(admin_conn, "acme", acme)

    with tenant_tx(app_conn, "acme") as tx:
        rows = tx.execute("SELECT tenant_id, recording_id FROM transcripts").fetchall()
    assert rows == [("acme", acme)]
    assert scalar(app_conn, "SELECT count(*) FROM transcripts") == 0
    with pytest.raises(errors.InsufficientPrivilege):  # RLS WITH CHECK
        with tenant_tx(app_conn, "acme") as tx:
            insert_transcript(tx, "demo", demo)


def test_transcripts_privileges(admin_conn: Conn, app_conn: Conn, api_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", recording)

    app_denied: tuple[LiteralString, ...] = (
        "UPDATE transcripts SET raw_ciphertext = '\\x00'::bytea",
        "DELETE FROM transcripts",
    )
    api_denied: tuple[LiteralString, ...] = (
        "SELECT raw_ciphertext FROM transcripts",
        "SELECT raw_nonce FROM transcripts",
        "SELECT key_id FROM transcripts",
        "SELECT * FROM transcripts",
    )
    for statement in app_denied:
        with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "demo") as tx:
            tx.execute(statement)
    for statement in api_denied:
        with pytest.raises(errors.InsufficientPrivilege), tenant_tx(api_conn, "demo") as tx:
            tx.execute(statement)
    with tenant_tx(api_conn, "demo") as tx:
        rows = tx.execute(
            "SELECT recording_id, duration_s, masked_text FROM transcripts"
        ).fetchall()
    assert rows == [(recording, 3.0, None)]
