"""Task 6.2: the `crm_actions` outbox table (migration 0013): protection, constraints, grants."""

from datetime import datetime
from typing import Any, Final
from uuid import UUID

import pytest
from psycopg import errors

from tests.integration.crm_fixtures import insert_crm_action
from tests.integration.meta import (
    find_fks_missing_tenant_id,
    find_unprotected_tables,
    tenant_tables,
)
from tests.integration.sqlutil import Conn, insert_recording, scalar
from voxrelay.db.tenancy import tenant_tx

pytestmark = pytest.mark.db

SLOT: Final = datetime.fromisoformat("2027-03-10T10:00+03:00")
OTHER_SLOT: Final = datetime.fromisoformat("2027-03-10T11:00+03:00")
FOUR_ROWS: Final = 4
GOOD_KEY: Final = "vxr-" + "0123456789abcdef" * 2


def _recording(admin: Conn, tenant: str = "demo", external_id: str = "call_001") -> UUID:
    return insert_recording(admin, tenant, external_id)


def test_crm_actions_table_is_protected(admin_conn: Conn) -> None:
    assert "crm_actions" in tenant_tables(admin_conn)
    assert find_unprotected_tables(admin_conn) == []
    assert find_fks_missing_tenant_id(admin_conn) == []
    flags = admin_conn.execute(
        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = 'crm_actions'"
    ).fetchone()
    assert flags == (True, True)


def test_defaults_and_columns(admin_conn: Conn) -> None:
    recording = _recording(admin_conn)

    insert_crm_action(admin_conn, "demo", recording, status="pending", idempotency_key=GOOD_KEY)

    row = admin_conn.execute(
        "SELECT status, attempts, http_status, response, kind, slot_start, created_at,"
        " updated_at FROM crm_actions"
    ).fetchone()
    assert row is not None
    assert row[:6] == ("pending", 0, None, None, "complaint", None)
    assert row[6] is not None
    assert row[7] is not None
    default_status = scalar(
        admin_conn,
        "SELECT column_default FROM information_schema.columns"
        " WHERE table_name = 'crm_actions' AND column_name = 'status'",
    )
    assert "pending" in default_status


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"idempotency_key": "vxr-short"}, id="key-too-short"),
        pytest.param({"idempotency_key": "vxr-" + "A" * 32}, id="key-uppercase"),
        pytest.param({"idempotency_key": "xyz-" + "a" * 32}, id="key-prefix"),
        pytest.param({"idempotency_key": "vxr-" + "a" * 33}, id="key-too-long"),
        pytest.param({"idempotency_key": "vxr-" + "a" * 32 + "\n"}, id="key-newline"),
        pytest.param({"kind": "refund"}, id="kind"),
        pytest.param({"status": "done"}, id="status"),
        pytest.param({"kind": "booking", "slot_start": None}, id="booking-needs-slot"),
        pytest.param({"kind": "complaint", "slot_start": SLOT}, id="complaint-has-no-slot"),
        pytest.param({"request_json": None}, id="request-required"),
    ],
)
def test_constraints_reject_bad_rows(admin_conn: Conn, override: dict[str, Any]) -> None:
    recording = _recording(admin_conn)
    base: dict[str, Any] = {"idempotency_key": GOOD_KEY}

    with pytest.raises((errors.CheckViolation, errors.NotNullViolation)):
        insert_crm_action(admin_conn, "demo", recording, **{**base, **override})

    assert scalar(admin_conn, "SELECT count(*) FROM crm_actions") == 0


def test_idempotency_key_is_unique_per_tenant(admin_conn: Conn) -> None:
    recording = _recording(admin_conn)
    insert_crm_action(admin_conn, "demo", recording, idempotency_key=GOOD_KEY)

    with pytest.raises(errors.UniqueViolation):
        insert_crm_action(
            admin_conn,
            "demo",
            recording,
            kind="booking",
            status="conflict",
            idempotency_key=GOOD_KEY,
        )

    other = _recording(admin_conn, "acme")  # another tenant may use the same key text
    insert_crm_action(admin_conn, "acme", other, idempotency_key=GOOD_KEY)


@pytest.mark.parametrize("live", ["pending", "in_flight", "succeeded"])
def test_at_most_one_live_action_per_kind(admin_conn: Conn, live: str) -> None:
    recording = _recording(admin_conn)
    insert_crm_action(admin_conn, "demo", recording, kind="booking", status=live)

    with pytest.raises(errors.UniqueViolation):
        insert_crm_action(
            admin_conn, "demo", recording, kind="booking", status="pending", slot_start=OTHER_SLOT
        )

    # a complaint is another kind; a second recording is another recording
    insert_crm_action(admin_conn, "demo", recording, kind="complaint", status=live)
    insert_crm_action(
        admin_conn,
        "demo",
        _recording(admin_conn, external_id="call_002"),
        kind="booking",
        status=live,
    )


def test_dead_actions_do_not_block_a_live_one(admin_conn: Conn) -> None:
    recording = _recording(admin_conn)
    for dead in ("conflict", "conflict", "failed_permanent"):
        insert_crm_action(admin_conn, "demo", recording, kind="booking", status=dead)

    insert_crm_action(admin_conn, "demo", recording, kind="booking", status="pending")

    assert scalar(admin_conn, "SELECT count(*) FROM crm_actions") == FOUR_ROWS


def test_the_recording_must_belong_to_the_same_tenant(admin_conn: Conn) -> None:
    acme_recording = _recording(admin_conn, "acme")

    with pytest.raises(errors.ForeignKeyViolation):
        insert_crm_action(admin_conn, "demo", acme_recording)
    with pytest.raises(errors.ForeignKeyViolation):
        insert_crm_action(admin_conn, "demo", UUID(int=1))


def test_crm_actions_rls_and_grants(admin_conn: Conn, app_conn: Conn, api_conn: Conn) -> None:
    demo_recording = _recording(admin_conn)
    acme_recording = _recording(admin_conn, "acme")
    second_recording = _recording(admin_conn, external_id="call_002")
    demo_action = insert_crm_action(admin_conn, "demo", demo_recording, status="pending")
    insert_crm_action(admin_conn, "acme", acme_recording, status="pending")

    with tenant_tx(app_conn, "acme") as tx:
        assert scalar(tx, "SELECT count(*) FROM crm_actions") == 1
        assert tx.execute(
            "SELECT count(*) FROM crm_actions WHERE id = %s", (demo_action,)
        ).fetchone() == (0,)
        cannot = tx.execute(
            "UPDATE crm_actions SET status = 'in_flight' WHERE id = %s", (demo_action,)
        )
        assert cannot.rowcount == 0
    assert scalar(app_conn, "SELECT count(*) FROM crm_actions") == 0  # no tenant context: no rows

    with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "acme") as tx:
        tx.execute(
            "INSERT INTO crm_actions (tenant_id, recording_id, kind, idempotency_key, request_json)"
            " VALUES ('demo', %s, 'complaint', %s, '{}')",
            (demo_recording, "vxr-" + "b" * 32),
        )

    with tenant_tx(app_conn, "demo") as tx:  # what the app role may do
        tx.execute(
            "UPDATE crm_actions SET status = 'in_flight', attempts = attempts + 1,"
            " http_status = NULL, response = NULL, updated_at = now() WHERE id = %s",
            (demo_action,),
        )
        tx.execute(
            "INSERT INTO crm_actions (tenant_id, recording_id, kind, idempotency_key, request_json)"
            " VALUES ('demo', %s, 'complaint', %s, '{}')",
            (second_recording, "vxr-" + "c" * 32),
        )

    for statement in (
        "DELETE FROM crm_actions",
        "UPDATE crm_actions SET request_json = '{\"x\":1}'",
        "UPDATE crm_actions SET idempotency_key = 'vxr-" + "d" * 32 + "'",
        "UPDATE crm_actions SET slot_start = now()",
        "UPDATE crm_actions SET kind = 'booking'",
        "UPDATE crm_actions SET recording_id = gen_random_uuid()",
        "UPDATE crm_actions SET tenant_id = 'acme'",
    ):
        with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "demo") as tx:
            tx.execute(statement)

    with pytest.raises(errors.InsufficientPrivilege), tenant_tx(api_conn, "demo") as tx:
        tx.execute("SELECT count(*) FROM crm_actions")
