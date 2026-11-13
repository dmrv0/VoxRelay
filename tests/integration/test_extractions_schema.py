"""Task 5.1: the `extractions` and `complaints` tables (forced RLS, composite FKs, constraints)."""

from typing import Any, LiteralString
from uuid import uuid4

import pytest
from psycopg import errors
from psycopg.types.json import Jsonb

from tests.integration.extract_fixtures import (
    insert_complaint,
    insert_extraction,
    seed_masked,
)
from tests.integration.meta import (
    find_fks_missing_tenant_id,
    find_unprotected_tables,
    tenant_tables,
)
from tests.integration.sqlutil import Conn, scalar
from voxrelay.db.tenancy import tenant_tx

pytestmark = pytest.mark.db

_INSERT_EXTRACTION: LiteralString = (
    "INSERT INTO extractions (tenant_id, recording_id, provider, model, extractor_version,"
    " masker_version, intent, has_meeting, has_complaint, complaint_summary)"
    " VALUES ('demo', %s, 'fake', 'fake-extract-1', 1, 5, %s, false, true, 'Billed twice.')"
)
_INSERT_COMPLAINT: LiteralString = (
    "INSERT INTO complaints (tenant_id, recording_id, summary) VALUES ('demo', %s, 'Billed twice.')"
)


def test_tables_protected(admin_conn: Conn) -> None:
    assert {"extractions", "complaints"} <= set(tenant_tables(admin_conn))
    assert find_unprotected_tables(admin_conn) == []
    assert find_fks_missing_tenant_id(admin_conn) == []


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"has_complaint": True, "complaint_summary": None}, id="complaint-no-summary"),
        pytest.param(
            {"has_complaint": True, "complaint_summary": "   "}, id="complaint-blank-summary"
        ),
        pytest.param(
            {"has_complaint": False, "complaint_summary": "Billed twice."},
            id="summary-without-complaint",
        ),
        pytest.param({"intent": Jsonb([])}, id="intent-not-an-object"),
        pytest.param({"extractor_version": 0}, id="version-zero"),
        pytest.param({"model": "bad model"}, id="model-charset"),
        pytest.param({"provider": "Groq!"}, id="provider-charset"),
    ],
)
def test_extraction_constraints(admin_conn: Conn, override: dict[str, Any]) -> None:
    seeded = seed_masked(admin_conn)

    with pytest.raises(errors.CheckViolation):
        insert_extraction(admin_conn, "demo", seeded.recording_id, **override)

    assert scalar(admin_conn, "SELECT count(*) FROM extractions") == 0


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"status": "created"}, id="created-without-id"),
        pytest.param({"crm_complaint_id": "c-1"}, id="id-while-pending"),
        pytest.param({"summary": "  "}, id="blank-summary"),
        pytest.param({"status": "sent"}, id="unknown-status"),
    ],
)
def test_complaint_constraints(admin_conn: Conn, override: dict[str, Any]) -> None:
    seeded = seed_masked(admin_conn)
    insert_extraction(admin_conn, "demo", seeded.recording_id)

    with pytest.raises(errors.CheckViolation):
        insert_complaint(admin_conn, "demo", seeded.recording_id, **override)

    assert scalar(admin_conn, "SELECT count(*) FROM complaints") == 0


def test_complaint_accepts_a_created_state_with_an_id(admin_conn: Conn) -> None:
    seeded = seed_masked(admin_conn)
    insert_extraction(admin_conn, "demo", seeded.recording_id)

    insert_complaint(
        admin_conn, "demo", seeded.recording_id, status="created", crm_complaint_id="c-1"
    )

    assert scalar(admin_conn, "SELECT status FROM complaints") == "created"


def test_foreign_keys(admin_conn: Conn) -> None:
    demo = seed_masked(admin_conn)
    seed_masked(admin_conn, tenant="acme")

    with pytest.raises(errors.ForeignKeyViolation):  # a complaint needs its extraction
        insert_complaint(admin_conn, "demo", demo.recording_id)
    with pytest.raises(errors.ForeignKeyViolation):  # an acme row on a demo recording
        insert_extraction(admin_conn, "acme", demo.recording_id)
    insert_extraction(admin_conn, "demo", demo.recording_id)
    with pytest.raises(errors.UniqueViolation):  # one extraction per recording
        insert_extraction(admin_conn, "demo", demo.recording_id)
    with pytest.raises(errors.ForeignKeyViolation):  # an extraction needs a transcript
        insert_extraction(admin_conn, "demo", uuid4())


def test_rls_isolation(admin_conn: Conn, app_conn: Conn) -> None:
    demo = seed_masked(admin_conn)
    acme = seed_masked(admin_conn, tenant="acme")
    for seeded, tenant in ((demo, "demo"), (acme, "acme")):
        insert_extraction(admin_conn, tenant, seeded.recording_id)
        insert_complaint(admin_conn, tenant, seeded.recording_id)

    for table in ("extractions", "complaints"):
        for tenant, seeded in (("acme", acme), ("demo", demo)):
            with tenant_tx(app_conn, tenant) as tx:
                rows = tx.execute(f"SELECT tenant_id, recording_id FROM {table}").fetchall()  # noqa: S608
            assert rows == [(tenant, seeded.recording_id)], (table, tenant)
        assert scalar(app_conn, f"SELECT count(*) FROM {table}") == 0  # noqa: S608 - no context
    with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "acme") as tx:
        tx.execute(_INSERT_COMPLAINT, (demo.recording_id,))


def test_privileges(admin_conn: Conn, app_conn: Conn, api_conn: Conn) -> None:
    seeded = seed_masked(admin_conn)
    recording = seeded.recording_id

    with tenant_tx(app_conn, "demo") as tx:  # the app may insert both, and update the status
        tx.execute(_INSERT_EXTRACTION, (recording, Jsonb({})))
        tx.execute(_INSERT_COMPLAINT, (recording,))
    with tenant_tx(app_conn, "demo") as tx:
        tx.execute(
            "UPDATE complaints SET status = 'created', crm_complaint_id = 'c-1', updated_at = now()"
        )
    assert scalar(admin_conn, "SELECT status FROM complaints") == "created"

    denied: tuple[LiteralString, ...] = (
        "UPDATE complaints SET summary = 'changed'",
        "UPDATE extractions SET complaint_summary = 'changed'",
        "UPDATE extractions SET has_meeting = true",
        "UPDATE extractions SET intent = '{}'::jsonb",
    )
    for statement in denied:
        with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "demo") as tx:
            tx.execute(statement)
    with pytest.raises(errors.InsufficientPrivilege), tenant_tx(api_conn, "demo") as tx:
        tx.execute("SELECT * FROM extractions")  # the API never reads extractions
    # Task 7.1 (migration 0014): the API reads complaints (every column) and may not write them.
    with tenant_tx(api_conn, "demo") as tx:
        assert len(tx.execute("SELECT * FROM complaints").fetchall()) == 1
    api_writes: tuple[LiteralString, ...] = (
        "UPDATE complaints SET status = 'pending', crm_complaint_id = NULL",
        "UPDATE complaints SET summary = 'changed'",
        "DELETE FROM complaints",
    )
    for write in api_writes:
        with pytest.raises(errors.InsufficientPrivilege), tenant_tx(api_conn, "demo") as tx:
            tx.execute(write)

    with tenant_tx(app_conn, "demo") as tx:  # the app may delete both (the replace path)
        tx.execute("DELETE FROM complaints")
        tx.execute("DELETE FROM extractions")
    assert scalar(admin_conn, "SELECT count(*) FROM extractions") == 0
    assert scalar(admin_conn, "SELECT count(*) FROM complaints") == 0
