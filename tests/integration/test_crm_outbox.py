"""Task 6.2 (builder's additions): `PostgresCrmStore` semantics and the re-run of a dead action.

Main-session decision B: a re-run after a `failed_permanent` action reuses the row of the same
`(tenant, key)` when the stored body is byte-identical (same key + same body = a replay, exactly
once); a different body is `crm_key_mismatch`. Never a unique-violation loop.
"""

from collections.abc import Callable
from datetime import datetime
from typing import Final

import pytest

from tests.fakes.crm import FakeCrm
from tests.integration.crm_fixtures import (
    EXACT_0310_10,
    SLOT_0310_10,
    SyncSeed,
    action_rows,
    insert_crm_action,
    meeting_of,
    run_sync,
    seed_sync,
)
from tests.integration.queue_fixtures import job_row
from tests.integration.sqlutil import Conn
from voxrelay.crm.body import booking_body, idempotency_key
from voxrelay.crm.store import PostgresCrmStore
from voxrelay.db.tenancy import TenantContextError
from voxrelay.queue.claim import claim_next_job, require_lease
from voxrelay.queue.errors import PermanentError
from voxrelay.queue.model import Outcome
from voxrelay.steps.base import StepContext

pytestmark = pytest.mark.db

CALL_ID: Final = "demo:call_001"
NOTE: Final = "Requested 2027-03-10 10:00 (Europe/Istanbul)"
LEASE_S: Final = 30
SLOT: Final = datetime.fromisoformat(SLOT_0310_10)
KEY: Final = idempotency_key("demo", "call_001", "booking", SLOT_0310_10)
BODY: Final = booking_body(CALL_ID, SLOT, SLOT, NOTE)
TWO_ATTEMPTS: Final = 2


def _store(admin: Conn, app: Conn) -> tuple[PostgresCrmStore, StepContext, SyncSeed]:
    seed = seed_sync(admin, meeting=EXACT_0310_10)
    lease = claim_next_job(app, "w-1", LEASE_S)
    assert lease is not None
    ctx = StepContext(lease, app, lambda: None)
    return PostgresCrmStore(ctx), ctx, seed


def test_require_lease_needs_an_open_transaction(admin_conn: Conn, app_conn: Conn) -> None:
    _, ctx, _ = _store(admin_conn, app_conn)

    with pytest.raises(TenantContextError):
        require_lease(app_conn, ctx.lease)


def test_insert_action_is_idempotent_for_an_identical_live_row(
    admin_conn: Conn, app_conn: Conn
) -> None:
    store, _, _ = _store(admin_conn, app_conn)

    first = store.insert_action("booking", SLOT, KEY, BODY)
    again = store.insert_action("booking", SLOT, KEY, BODY)

    assert (first.status, again.status, again.id) == ("pending", "pending", first.id)
    assert again.request_json == BODY
    assert len(action_rows(admin_conn)) == 1


def test_insert_action_with_another_body_for_the_same_key_is_a_mismatch(
    admin_conn: Conn, app_conn: Conn
) -> None:
    store, _, _ = _store(admin_conn, app_conn)
    store.insert_action("booking", SLOT, KEY, BODY)

    with pytest.raises(PermanentError) as excinfo:
        store.insert_action("booking", SLOT, KEY, BODY.replace(b"Requested", b"Changed"))

    assert excinfo.value.error.code == "crm_key_mismatch"
    assert action_rows(admin_conn)[0]["request_json"].encode() == BODY


def test_a_failed_permanent_row_is_revived_when_the_body_is_identical(
    admin_conn: Conn, app_conn: Conn
) -> None:
    store, _, seed = _store(admin_conn, app_conn)
    insert_crm_action(
        admin_conn,
        "demo",
        seed.recording_id,
        kind="booking",
        idempotency_key=KEY,
        request_json=BODY.decode(),
        status="failed_permanent",
        http_status=422,
    )

    revived = store.insert_action("booking", SLOT, KEY, BODY)

    assert revived.status == "pending"
    (row,) = action_rows(admin_conn)
    assert (row["status"], row["http_status"], row["response"]) == ("pending", None, None)


def test_mark_sent_counts_every_send_and_record_conflict_remembers_a_slot_once(
    admin_conn: Conn, app_conn: Conn
) -> None:
    store, _, seed = _store(admin_conn, app_conn)
    action = store.insert_action("booking", SLOT, KEY, BODY)

    store.mark_sent(action)
    store.mark_sent(action)
    store.record_conflict(action)
    store.record_conflict(action)

    (row,) = action_rows(admin_conn)
    assert (row["status"], row["attempts"], row["http_status"]) == ("conflict", 2, 409)
    assert meeting_of(admin_conn, seed.recording_id)["tried_slots"] == [SLOT]


def test_a_rerun_after_a_permanent_rejection_of_the_same_slot_replays_exactly_once(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, meeting=EXACT_0310_10)
    insert_crm_action(
        admin_conn,
        "demo",
        seed.recording_id,
        kind="booking",
        idempotency_key=KEY,
        request_json=BODY.decode(),
        status="failed_permanent",
        http_status=422,
    )
    fake = FakeCrm()

    first = run_sync(app_conn, connect_app, fake)

    assert first.outcome is Outcome.OK
    (row,) = action_rows(admin_conn)
    assert (row["status"], row["http_status"]) == ("succeeded", 201)
    assert [p.key for p in fake.posts()] == [KEY]
    assert job_row(admin_conn, seed.job_id)["state"] == "done"


def test_a_rerun_with_a_different_frozen_body_ends_as_a_key_mismatch(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, meeting=EXACT_0310_10)
    insert_crm_action(
        admin_conn,
        "demo",
        seed.recording_id,
        kind="booking",
        idempotency_key=KEY,
        request_json="{}",
        status="failed_permanent",
        http_status=422,
    )
    fake = FakeCrm()

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, seed.job_id)
    assert (job["state"], job["last_error_code"]) == ("failed", "crm_key_mismatch")
    assert fake.posts() == []
    (row,) = action_rows(admin_conn)
    assert (row["status"], row["request_json"]) == ("failed_permanent", "{}")


def test_load_reads_an_unresolved_meeting_without_a_window(
    admin_conn: Conn, app_conn: Conn
) -> None:
    store, _, seed = _store(admin_conn, app_conn)
    admin_conn.execute(
        "UPDATE meetings SET requested_kind = NULL, requested_start = NULL, requested_end = NULL,"
        " note = NULL, status = 'needs_follow_up', follow_up_reason = 'invalid_date'"
        " WHERE recording_id = %s",
        (seed.recording_id,),
    )

    data = store.load()

    assert data.meeting is not None
    assert (data.meeting.status, data.meeting.window, data.meeting.note) == (
        "needs_follow_up",
        None,
        None,
    )
    assert (data.external_id, data.has_meeting, data.has_complaint) == ("call_001", True, False)
