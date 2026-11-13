"""Task 5.2: the `meetings` table (migration 0010): protection, constraints, isolation, grants."""

from datetime import datetime
from typing import Any, LiteralString

import psycopg
import pytest
from psycopg import errors

from tests.integration.meetings_fixtures import insert_meeting, seed_extraction
from tests.integration.meta import (
    find_fks_missing_tenant_id,
    find_unprotected_tables,
    tenant_tables,
)
from tests.integration.sqlutil import Conn, insert_recording, scalar
from voxrelay.db.tenancy import tenant_tx

pytestmark = pytest.mark.db

START = datetime.fromisoformat("2027-03-09T16:00+03:00")
FOUR = 4
SLOT = datetime.fromisoformat("2027-03-09T17:00+03:00")


def test_meetings_table_protected(admin_conn: Conn) -> None:
    assert "meetings" in tenant_tables(admin_conn)
    assert find_unprotected_tables(admin_conn) == []
    assert find_fks_missing_tenant_id(admin_conn) == []


@pytest.mark.parametrize(
    "override",
    [
        pytest.param(
            {"status": "booked", "booked_slot_start": SLOT, "crm_booking_id": None},
            id="booked-without-id",
        ),
        pytest.param({"status": "booked"}, id="booked-without-slot"),
        pytest.param({"crm_booking_id": "b1"}, id="id-without-booked"),
        pytest.param({"requested_kind": None, "note": None}, id="kind-null-with-pending"),
        pytest.param({"note": None}, id="kind-without-note"),
        pytest.param(
            {"requested_kind": "window", "requested_end": START}, id="window-end-equals-start"
        ),
        pytest.param(
            {
                "requested_kind": "window",
                "requested_end": datetime.fromisoformat("2027-03-09T10:00+03:00"),
            },
            id="window-end-before-start",
        ),
        pytest.param(
            {"status": "needs_follow_up", "follow_up_reason": "Bad Reason!"}, id="bad-reason-code"
        ),
        pytest.param({"requested_kind": "sometime"}, id="unknown-kind"),
        pytest.param({"status": "done"}, id="unknown-status"),
    ],
)
def test_meetings_constraints(admin_conn: Conn, override: dict[str, Any]) -> None:
    recording = seed_extraction(admin_conn)

    with pytest.raises(psycopg.errors.CheckViolation):
        insert_meeting(admin_conn, "demo", recording, **override)

    assert scalar(admin_conn, "SELECT count(*) FROM meetings") == 0


def test_meetings_accept_valid_shapes(admin_conn: Conn) -> None:
    exact = seed_extraction(admin_conn, "demo", "call_001")
    asap = seed_extraction(admin_conn, "demo", "call_002")
    unresolved = seed_extraction(admin_conn, "demo", "call_003")
    booked = seed_extraction(admin_conn, "demo", "call_004")

    insert_meeting(admin_conn, "demo", exact)
    insert_meeting(
        admin_conn,
        "demo",
        asap,
        requested_kind="asap",
        requested_start=None,
        note="Requested as soon as possible",
    )
    insert_meeting(
        admin_conn,
        "demo",
        unresolved,
        requested_kind=None,
        requested_start=None,
        note=None,
        status="needs_follow_up",
        follow_up_reason="invalid_date",
    )
    insert_meeting(
        admin_conn, "demo", booked, status="booked", booked_slot_start=SLOT, crm_booking_id="b1"
    )

    assert scalar(admin_conn, "SELECT count(*) FROM meetings") == FOUR
    assert (
        scalar(admin_conn, "SELECT tried_slots FROM meetings WHERE recording_id = %s", (exact,))
        == []
    )


def test_meetings_unresolved_needs_invalid_date_reason(admin_conn: Conn) -> None:
    recording = seed_extraction(admin_conn)

    with pytest.raises(errors.CheckViolation):
        insert_meeting(
            admin_conn,
            "demo",
            recording,
            requested_kind=None,
            note=None,
            status="needs_follow_up",
            follow_up_reason="no_slot",
        )


def test_meetings_follow_up_without_a_reason_needs_a_request(admin_conn: Conn) -> None:
    # NULL = NULL-ish: `follow_up_reason = 'invalid_date'` is NULL for a NULL reason, and a CHECK
    # passes on NULL, so migration 0011 compares with IS NOT DISTINCT FROM.
    recording = seed_extraction(admin_conn)

    with pytest.raises(errors.CheckViolation):
        insert_meeting(
            admin_conn,
            "demo",
            recording,
            requested_kind=None,
            note=None,
            status="needs_follow_up",
            follow_up_reason=None,
        )
    assert scalar(admin_conn, "SELECT count(*) FROM meetings") == 0


def test_meetings_follow_up_without_a_reason_is_fine_with_a_request(admin_conn: Conn) -> None:
    recording = seed_extraction(admin_conn)

    insert_meeting(admin_conn, "demo", recording, status="needs_follow_up", follow_up_reason=None)

    assert scalar(admin_conn, "SELECT count(*) FROM meetings") == 1


def test_meetings_need_an_extraction(admin_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")

    with pytest.raises(errors.ForeignKeyViolation):
        insert_meeting(admin_conn, "demo", recording)


def test_cross_tenant_fk_rejected_for_meetings(admin_conn: Conn) -> None:
    demo_recording = seed_extraction(admin_conn, "demo")

    with pytest.raises(errors.ForeignKeyViolation):
        insert_meeting(admin_conn, "acme", demo_recording)


def test_one_meeting_per_recording(admin_conn: Conn) -> None:
    recording = seed_extraction(admin_conn)
    insert_meeting(admin_conn, "demo", recording)

    with pytest.raises(errors.UniqueViolation):
        insert_meeting(admin_conn, "demo", recording)


def test_meetings_rls_isolation(admin_conn: Conn, app_conn: Conn) -> None:
    demo = seed_extraction(admin_conn, "demo")
    acme = seed_extraction(admin_conn, "acme")
    insert_meeting(admin_conn, "demo", demo)
    insert_meeting(admin_conn, "acme", acme)

    with tenant_tx(app_conn, "acme") as tx:
        rows = tx.execute("SELECT tenant_id, recording_id FROM meetings").fetchall()
    assert rows == [("acme", acme)]
    with tenant_tx(app_conn, "demo") as tx:
        rows = tx.execute("SELECT tenant_id, recording_id FROM meetings").fetchall()
    assert rows == [("demo", demo)]
    assert scalar(app_conn, "SELECT count(*) FROM meetings") == 0  # no tenant context
    with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "acme") as tx:
        tx.execute(
            "INSERT INTO meetings (tenant_id, recording_id, requested_kind, note)"
            " VALUES ('demo', %s, 'asap', 'Requested as soon as possible')",
            (demo,),
        )


def test_meetings_privileges(admin_conn: Conn, app_conn: Conn, api_conn: Conn) -> None:
    recording = seed_extraction(admin_conn)
    insert_meeting(admin_conn, "demo", recording)

    app_denied: tuple[LiteralString, ...] = (
        "UPDATE meetings SET note = 'changed'",
        "UPDATE meetings SET requested_kind = 'asap'",
        "UPDATE meetings SET requested_start = now()",
        "UPDATE meetings SET requested_end = now()",
        "UPDATE meetings SET requested_phrase = 'changed'",
    )
    for statement in app_denied:
        with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "demo") as tx:
            tx.execute(statement)
    # Task 7.1 (migration 0014): the API reads the outcome columns, never `tried_slots`.
    api_denied: tuple[LiteralString, ...] = (
        "SELECT * FROM meetings",
        "SELECT tried_slots FROM meetings",
        "SELECT created_at FROM meetings",
        "UPDATE meetings SET note = 'changed'",
        "DELETE FROM meetings",
    )
    for denied_read in api_denied:
        with pytest.raises(errors.InsufficientPrivilege), tenant_tx(api_conn, "demo") as tx:
            tx.execute(denied_read)
    with tenant_tx(api_conn, "demo") as tx:
        api_rows = tx.execute(
            "SELECT tenant_id, recording_id, requested_kind, requested_start, requested_end,"
            " requested_phrase, note, status, booked_slot_start, crm_booking_id,"
            " follow_up_reason, updated_at FROM meetings"
        ).fetchall()
    assert len(api_rows) == 1
    with tenant_tx(app_conn, "demo") as tx:
        tx.execute(
            "UPDATE meetings SET status = 'needs_follow_up', follow_up_reason = 'no_slot',"
            " tried_slots = %s, updated_at = now()",
            ([SLOT],),
        )
    assert scalar(admin_conn, "SELECT status FROM meetings") == "needs_follow_up"
    assert scalar(admin_conn, "SELECT note FROM meetings") == (
        "Requested 2027-03-09 16:00 (Europe/Istanbul)"
    )


def test_app_may_insert_and_delete_meetings(admin_conn: Conn, app_conn: Conn) -> None:
    recording = seed_extraction(admin_conn)

    with tenant_tx(app_conn, "demo") as tx:
        tx.execute(
            "INSERT INTO meetings (tenant_id, recording_id, requested_kind, note)"
            " VALUES ('demo', %s, 'asap', 'Requested as soon as possible')",
            (recording,),
        )
    assert scalar(admin_conn, "SELECT count(*) FROM meetings") == 1
    with tenant_tx(app_conn, "demo") as tx:
        tx.execute("DELETE FROM meetings")
    assert scalar(admin_conn, "SELECT count(*) FROM meetings") == 0
