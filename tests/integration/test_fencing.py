"""Task 2.1: lease-token fencing of every completing write (advance, retry, fail, heartbeat)."""

import math
from typing import Any
from uuid import UUID

import pytest

from tests.integration.queue_fixtures import (
    force_expire,
    insert_job,
    job_events,
    job_row,
    seconds_from_now,
)
from tests.integration.sqlutil import Conn, insert_recording
from voxrelay.db.tenancy import TenantContextError, tenant_tx
from voxrelay.queue.claim import (
    LeaseLost,
    advance,
    claim_next_job,
    fail_job,
    heartbeat,
    record_lease_lost,
    schedule_retry,
)
from voxrelay.queue.model import ErrorClass, JobError, Lease, Step

pytestmark = pytest.mark.db

LEASE_S = 30
DURATION_MS = 5
SECOND_TRY = 2
RETRY_DELAY_S = 60
DELAY_LOW_S = 58
DELAY_HIGH_S = 61
WAITS_BEFORE = 2
LOCK_MESSAGE = "lease lost"
TRANSIENT_500 = JobError(ErrorClass.TRANSIENT, "http_500", "http status=500")
RATE_LIMITED = JobError(ErrorClass.RATE_LIMITED, "http_429")
TRUNCATED = JobError(ErrorClass.PERMANENT, "audio_truncated")
LEASE_COLUMNS = ("lease_token", "lease_until", "locked_by")
ERROR_COLUMNS = ("last_error_class", "last_error_code", "last_error_message")


def _seed(admin: Conn, **columns: Any) -> UUID:
    """One demo recording `call_001` with a due job (columns as for `insert_job`)."""
    recording = insert_recording(admin, "demo", "call_001")
    return insert_job(admin, "demo", recording, **columns)


def _claim(app: Conn, worker_id: str = "w-1", tenant: str = "demo") -> Lease:
    lease = claim_next_job(app, worker_id, LEASE_S)
    assert lease is not None, "expected a claimable job"
    assert lease.tenant_id == tenant
    return lease


def _stale_and_current(admin: Conn, app: Conn) -> tuple[UUID, Lease, Lease]:
    """Worker w-a loses its lease to w-b; returns (job id, stale lease a, current lease b)."""
    job_id = _seed(admin)
    stale = _claim(app, "w-a")
    force_expire(admin, job_id)
    current = _claim(app, "w-b")
    return job_id, stale, current


def _advance(app: Conn, lease: Lease, duration_ms: int = DURATION_MS) -> Step:
    with tenant_tx(app, lease.tenant_id) as tx:
        return advance(tx, lease, duration_ms=duration_ms)


def _retry(app: Conn, lease: Lease, error: JobError, **flags: Any) -> None:
    options: dict[str, Any] = {
        "delay_s": RETRY_DELAY_S,
        "refund_attempt": False,
        "count_rate_limit_wait": False,
    }
    schedule_retry(app, lease, error, **{**options, **flags})


def test_advance_moves_to_next_step_and_clears_lease(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(
        admin_conn, rate_limited_waits=WAITS_BEFORE, last_error=("transient", "http_500", "old")
    )
    lease = _claim(app_conn)

    new_step = _advance(app_conn, lease)

    assert new_step is Step.MASK
    row = job_row(admin_conn, job_id)
    assert (row["step"], row["state"]) == ("mask", "queued")
    assert (row["attempts"], row["rate_limited_waits"]) == (0, 0)
    assert all(row[column] is None for column in LEASE_COLUMNS + ERROR_COLUMNS)
    assert seconds_from_now(admin_conn, job_id, "next_run_at") <= 0
    (event,) = job_events(admin_conn, job_id)
    assert event["outcome"] == "ok"
    assert event["step"] == "transcribe"
    assert event["attempt"] == 1
    assert event["worker_id"] == "w-1"
    assert event["duration_ms"] == DURATION_MS


def test_advance_walks_every_step_to_done(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn)

    steps = []
    for _ in range(4):
        lease = _claim(app_conn)
        assert lease.attempt == 1
        steps.append(_advance(app_conn, lease))

    assert steps == [Step.MASK, Step.EXTRACT, Step.CRM_SYNC, Step.DONE]
    assert job_row(admin_conn, job_id)["state"] == "done"
    assert [event["step"] for event in job_events(admin_conn, job_id)] == [
        "transcribe",
        "mask",
        "extract",
        "crm_sync",
    ]


def test_advance_from_crm_sync_marks_done(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn, step="crm_sync")
    lease = _claim(app_conn)

    new_step = _advance(app_conn, lease)

    assert new_step is Step.DONE
    row = job_row(admin_conn, job_id)
    assert (row["step"], row["state"]) == ("done", "done")
    assert all(row[column] is None for column in LEASE_COLUMNS)
    assert claim_next_job(app_conn, "w-1", LEASE_S) is None


def test_stale_token_write_is_rejected(admin_conn: Conn, app_conn: Conn) -> None:
    job_id, stale, current = _stale_and_current(admin_conn, app_conn)
    row_before = job_row(admin_conn, job_id)
    events_before = job_events(admin_conn, job_id)

    with pytest.raises(LeaseLost) as excinfo:
        _advance(app_conn, stale)
    with pytest.raises(LeaseLost):
        _retry(app_conn, stale, TRANSIENT_500)
    with pytest.raises(LeaseLost):
        fail_job(app_conn, stale, TRUNCATED)
    with pytest.raises(LeaseLost):
        heartbeat(app_conn, stale, LEASE_S)

    assert excinfo.value.job_id == stale.job_id
    assert str(excinfo.value) == LOCK_MESSAGE
    row = job_row(admin_conn, job_id)
    assert row == row_before
    assert row["lease_token"] == current.token
    assert (row["step"], row["state"]) == ("transcribe", "running")
    assert job_events(admin_conn, job_id) == events_before
    assert {event["outcome"] for event in events_before} == {"lease_lost"}
    with tenant_tx(app_conn, "demo") as tx:
        raw = tx.execute(
            "UPDATE jobs SET attempts = 0 WHERE id = %s AND lease_token = %s",
            (job_id, stale.token),
        )
        assert raw.rowcount == 0


def test_fenced_write_rolls_back_step_output(admin_conn: Conn, app_conn: Conn) -> None:
    job_id, stale, _ = _stale_and_current(admin_conn, app_conn)

    with pytest.raises(LeaseLost), tenant_tx(app_conn, "demo") as tx:
        tx.execute(
            "INSERT INTO job_events (tenant_id, job_id, step, attempt, outcome, error_class,"
            " error_code) VALUES ('demo', %s, 'transcribe', 1, 'transient', 'transient',"
            " 'probe')",
            (job_id,),
        )
        advance(tx, stale, duration_ms=1)

    assert [event["error_code"] for event in job_events(admin_conn, job_id)] == ["lease_expired"]


def test_fence_respects_tenant_context(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)
    before = job_row(admin_conn, job_id)

    with pytest.raises(LeaseLost), tenant_tx(app_conn, "acme") as tx:
        advance(tx, lease, duration_ms=1)

    assert job_row(admin_conn, job_id) == before
    assert job_events(admin_conn, job_id) == []


def test_advance_requires_open_transaction(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)

    with pytest.raises(TenantContextError):
        advance(app_conn, lease, duration_ms=1)

    assert job_row(admin_conn, job_id)["step"] == "transcribe"


def test_fencing_is_the_token_not_the_clock(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)
    force_expire(admin_conn, job_id)  # lease_until passed, but nobody took the job over

    assert heartbeat(app_conn, lease, LEASE_S) > lease.until
    assert seconds_from_now(admin_conn, job_id, "lease_until") > 0
    force_expire(admin_conn, job_id)
    assert _advance(app_conn, lease) is Step.MASK


def test_lease_cannot_be_used_after_it_completed(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)
    _advance(app_conn, lease)
    row_after_advance = job_row(admin_conn, job_id)

    with pytest.raises(LeaseLost):
        _advance(app_conn, lease)
    with pytest.raises(LeaseLost):
        heartbeat(app_conn, lease, LEASE_S)
    with pytest.raises(LeaseLost):
        fail_job(app_conn, lease, TRUNCATED)

    assert job_row(admin_conn, job_id) == row_after_advance
    assert len(job_events(admin_conn, job_id)) == 1


def test_schedule_retry_sets_delay_and_accounting(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)

    _retry(app_conn, lease, TRANSIENT_500)

    row = job_row(admin_conn, job_id)
    assert row["state"] == "retry_wait"
    assert DELAY_LOW_S <= seconds_from_now(admin_conn, job_id, "next_run_at") <= DELAY_HIGH_S
    assert (row["attempts"], row["rate_limited_waits"]) == (1, 0)
    assert (row["last_error_class"], row["last_error_code"], row["last_error_message"]) == (
        "transient",
        "http_500",
        "http status=500",
    )
    assert all(row[column] is None for column in LEASE_COLUMNS)
    (event,) = job_events(admin_conn, job_id)
    assert (event["outcome"], event["error_class"], event["error_code"]) == (
        "transient",
        "transient",
        "http_500",
    )
    assert (event["attempt"], event["step"], event["worker_id"]) == (1, "transcribe", "w-1")
    assert event["message"] == "http status=500"


def test_schedule_retry_refunds_attempt_and_counts_rate_limit_wait(
    admin_conn: Conn, app_conn: Conn
) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)

    _retry(app_conn, lease, RATE_LIMITED, refund_attempt=True, count_rate_limit_wait=True)

    row = job_row(admin_conn, job_id)
    assert (row["state"], row["attempts"], row["rate_limited_waits"]) == ("retry_wait", 0, 1)
    assert row["last_error_class"] == "rate_limited"
    (event,) = job_events(admin_conn, job_id)
    assert event["outcome"] == "rate_limited"
    assert event["attempt"] == 1


def test_schedule_retry_with_zero_delay_is_due_at_once(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)

    _retry(app_conn, lease, TRANSIENT_500, delay_s=0, duration_ms=DURATION_MS)

    assert job_events(admin_conn, job_id)[0]["duration_ms"] == DURATION_MS
    again = _claim(app_conn, "w-2")
    assert again.job_id == job_id
    assert again.attempt == SECOND_TRY


def test_fail_job_records_reason(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)

    fail_job(app_conn, lease, TRUNCATED)

    row = job_row(admin_conn, job_id)
    assert (row["state"], row["step"], row["attempts"]) == ("failed", "transcribe", 1)
    assert (row["last_error_class"], row["last_error_code"]) == ("permanent", "audio_truncated")
    assert all(row[column] is None for column in LEASE_COLUMNS)
    (event,) = job_events(admin_conn, job_id)
    assert (event["outcome"], event["error_code"], event["attempt"]) == (
        "permanent",
        "audio_truncated",
        1,
    )
    assert claim_next_job(app_conn, "w-1", LEASE_S) is None


def test_record_lease_lost_appends_event(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)
    row_before = job_row(admin_conn, job_id)

    record_lease_lost(app_conn, lease, duration_ms=DURATION_MS)

    assert job_row(admin_conn, job_id) == row_before
    (event,) = job_events(admin_conn, job_id)
    assert event["outcome"] == "lease_lost"
    assert event["error_code"] == "lease_lost"
    assert (event["worker_id"], event["step"], event["attempt"]) == ("w-1", "transcribe", 1)
    assert event["duration_ms"] == DURATION_MS


def test_record_lease_lost_works_for_a_stale_lease(admin_conn: Conn, app_conn: Conn) -> None:
    job_id, stale, current = _stale_and_current(admin_conn, app_conn)
    row_before = job_row(admin_conn, job_id)

    record_lease_lost(app_conn, stale)

    assert job_row(admin_conn, job_id) == row_before
    assert row_before["lease_token"] == current.token
    events = job_events(admin_conn, job_id)
    assert [(e["error_code"], e["worker_id"]) for e in events] == [
        ("lease_expired", "w-a"),
        ("lease_lost", "w-a"),
    ]


@pytest.mark.parametrize("delay_s", [-1.0, math.nan, math.inf, -math.inf])
def test_bad_delay_rejected(admin_conn: Conn, app_conn: Conn, delay_s: float) -> None:
    job_id = _seed(admin_conn)
    lease = _claim(app_conn)
    row_before = job_row(admin_conn, job_id)

    with pytest.raises(ValueError):
        _retry(app_conn, lease, TRANSIENT_500, delay_s=delay_s)

    assert job_row(admin_conn, job_id) == row_before
    assert job_events(admin_conn, job_id) == []
