"""Task 6.3: recovery drills of the real `crm_sync` step against the unmodified `crm-mock`.

The mock runs as a subprocess with its own temp state file; the step and the client are the
production ones over real HTTP (`RecordingTransport` only notes each request). A "dead worker" is
played by posting from the test with the same client; a lost database by deleting the outbox and
resetting the rows. Each drill ends with what `GET /bookings` / `GET /complaints` hold.
"""

from collections.abc import Callable
from datetime import datetime
from typing import Any, Final

import pytest

from tests.integration.crm_fixtures import (
    EXACT_0310_10,
    SLOT_0310_10,
    SUMMARY,
    action_rows,
    complaint_of,
    insert_crm_action,
    meeting_of,
    seed_sync,
)
from tests.integration.crm_mock_fixtures import RealCrm, real_step
from tests.integration.crm_mock_fixtures import real_crm as real_crm  # noqa: PLC0414
from tests.integration.queue_fixtures import job_row
from tests.integration.sqlutil import Conn
from tests.integration.transcribe_fixtures import run_registry
from voxrelay.crm.body import booking_body, call_id, complaint_body, idempotency_key
from voxrelay.crm.client import PostOutcome
from voxrelay.queue.jobs import rewind_all
from voxrelay.queue.model import Outcome, Step

pytestmark = pytest.mark.db

CALL_ID: Final = call_id("demo", "call_001")
CREATED: Final = 201
CONFLICT: Final = 409
UNPROCESSABLE: Final = 422
PREBOOKED_0309_16: Final = "2027-03-09T16:00:00+03:00"
OTHER_SUMMARY: Final = "Another synthetic complaint text."


def at(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _booking_key(slot: str) -> str:
    return idempotency_key("demo", "call_001", "booking", slot)


def _complaint_key() -> str:
    return idempotency_key("demo", "call_001", "complaint", None)


def _run(app: Conn, connect: Callable[[], Conn], step: Any) -> Outcome:
    return run_registry(app, connect, {Step.CRM_SYNC: step}).outcome


def test_crash_after_commit_replays(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    real_crm: Callable[[bool], RealCrm],
) -> None:
    crm = real_crm(False)
    seed = seed_sync(admin_conn, meeting=EXACT_0310_10)
    note = meeting_of(admin_conn, seed.recording_id)["note"]
    body = booking_body(CALL_ID, at(SLOT_0310_10), at(SLOT_0310_10), note)
    insert_crm_action(
        admin_conn,
        "demo",
        seed.recording_id,
        kind="booking",
        slot_start=at(SLOT_0310_10),
        idempotency_key=_booking_key(SLOT_0310_10),
        request_json=body.decode(),
        status="in_flight",
        attempts=1,
    )

    with real_step(crm) as (step, transport):
        dead = step.client.post("/bookings", _booking_key(SLOT_0310_10), body)  # the dead worker
        assert (dead.outcome, dead.status) == (PostOutcome.SUCCESS, CREATED)
        assert dead.record is not None

        assert _run(app_conn, connect_app, step) is Outcome.OK

        assert [(c.status, c.replayed) for c in transport.posts("/bookings")] == [
            (CREATED, False),
            (CREATED, True),
        ]
        assert transport.count("GET", "/slots") == 0  # the frozen body was resent, nothing chosen

    bookings, complaints = crm.records()
    assert [(b["call_id"], b["id"]) for b in bookings] == [(CALL_ID, dead.record["id"])]
    assert complaints == []
    stored = meeting_of(admin_conn, seed.recording_id)
    assert (stored["status"], stored["crm_booking_id"]) == ("booked", dead.record["id"])
    assert stored["booked_slot_start"] == at(SLOT_0310_10)
    (row,) = action_rows(admin_conn)
    assert (row["status"], row["http_status"]) == ("succeeded", CREATED)
    assert job_row(admin_conn, seed.job_id)["state"] == "done"


def test_db_reset_adopts_existing_records(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    real_crm: Callable[[bool], RealCrm],
) -> None:
    crm = real_crm(False)
    seed = seed_sync(admin_conn, complaint=SUMMARY, meeting=EXACT_0310_10)
    with real_step(crm) as (step, _):
        assert _run(app_conn, connect_app, step) is Outcome.OK
    before = crm.records()
    assert (len(before[0]), len(before[1])) == (1, 1)
    booking_id, complaint_id = before[0][0]["id"], before[1][0]["id"]

    # What a fresh database looks like while the CRM kept its records.
    admin_conn.execute("DELETE FROM crm_actions")
    admin_conn.execute(
        "UPDATE meetings SET status = 'pending', booked_slot_start = NULL, crm_booking_id = NULL"
    )
    admin_conn.execute("UPDATE complaints SET status = 'pending', crm_complaint_id = NULL")
    assert [r.external_id for r in rewind_all(app_conn, "demo", Step.CRM_SYNC)] == ["call_001"]

    with real_step(crm) as (step, transport):
        assert _run(app_conn, connect_app, step) is Outcome.OK
        assert transport.posts() == []

    assert crm.records() == before  # same records, same ids, nothing new
    meeting = meeting_of(admin_conn, seed.recording_id)
    assert (meeting["status"], meeting["crm_booking_id"]) == ("booked", booking_id)
    assert meeting["booked_slot_start"] == at(SLOT_0310_10)
    complaint = complaint_of(admin_conn, seed.recording_id)
    assert (complaint["status"], complaint["crm_complaint_id"]) == ("created", complaint_id)
    job = job_row(admin_conn, seed.job_id)
    assert (job["step"], job["state"]) == ("done", "done")


@pytest.mark.parametrize("live_row", [False, True], ids=["found_by_lookup", "resend_gets_422"])
def test_key_mismatch_adopts_by_call_id(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    real_crm: Callable[[bool], RealCrm],
    live_row: bool,
) -> None:
    crm = real_crm(False)
    seed = seed_sync(admin_conn, complaint=SUMMARY)
    if live_row:  # the outbox row exists, so the step resends it and meets the 422
        insert_crm_action(
            admin_conn,
            "demo",
            seed.recording_id,
            kind="complaint",
            idempotency_key=_complaint_key(),
            request_json=complaint_body(CALL_ID, SUMMARY).decode(),
            status="pending",
        )

    with real_step(crm) as (step, transport):
        first = step.client.post(
            "/complaints", _complaint_key(), complaint_body(CALL_ID, OTHER_SUMMARY)
        )
        assert first.record is not None

        assert _run(app_conn, connect_app, step) is Outcome.OK

        expected = [CREATED, UNPROCESSABLE] if live_row else [CREATED]
        assert [c.status for c in transport.posts("/complaints")] == expected

    (record,) = crm.records()[1]
    assert (record["id"], record["summary"]) == (first.record["id"], OTHER_SUMMARY)
    stored = complaint_of(admin_conn, seed.recording_id)
    assert (stored["status"], stored["crm_complaint_id"]) == ("created", first.record["id"])
    assert job_row(admin_conn, seed.job_id)["state"] == "done"
    if live_row:
        (row,) = action_rows(admin_conn)
        assert (row["status"], row["http_status"]) == ("failed_permanent", UNPROCESSABLE)


def test_booking_key_mismatch_without_record_tries_the_next_slot(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    real_crm: Callable[[bool], RealCrm],
) -> None:
    crm = real_crm(False)
    seed = seed_sync(admin_conn, meeting=EXACT_0310_10)
    stranger = (
        b'{"call_id":"someone:else","slot_start":"' + PREBOOKED_0309_16.encode() + b'"}'
    )  # a prebooked slot: the mock stores a 409 under our key and creates nothing

    with real_step(crm) as (step, transport):
        taken = step.client.post("/bookings", _booking_key(SLOT_0310_10), stranger)
        assert (taken.outcome, taken.status) == (PostOutcome.CONFLICT, CONFLICT)

        assert _run(app_conn, connect_app, step) is Outcome.OK

        assert [c.status for c in transport.posts("/bookings")] == [
            CONFLICT,
            UNPROCESSABLE,
            CREATED,
        ]

    (booking,) = crm.records()[0]  # a booking for the call_id, on the next slot
    assert booking["call_id"] == CALL_ID
    assert booking["slot_start"] != SLOT_0310_10
    first, second = action_rows(admin_conn)
    assert (first["status"], first["http_status"]) == ("conflict", CONFLICT)
    assert (second["status"], second["http_status"]) == ("succeeded", CREATED)
    meeting = meeting_of(admin_conn, seed.recording_id)
    assert (meeting["status"], meeting["crm_booking_id"]) == ("booked", booking["id"])
    assert at(SLOT_0310_10) in meeting["tried_slots"]
    assert job_row(admin_conn, seed.job_id)["state"] == "done"
