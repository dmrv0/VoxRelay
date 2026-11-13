"""Task 2.1 (builder): attempts counted at claim, empty messages, delay bounds, aware leases."""

from uuid import UUID

import pytest

from tests.integration.queue_fixtures import (
    count_events,
    force_expire,
    job_events,
    job_row,
    seconds_from_now,
    seed_jobs,
)
from tests.integration.sqlutil import Conn
from voxrelay.queue.claim import MAX_DELAY_S, claim_next_job, schedule_retry
from voxrelay.queue.model import ErrorClass, JobError, Lease

pytestmark = pytest.mark.db

LEASE_S = 30
CRASHES = 3
SECONDS_SLACK = 5
FRACTIONAL_DELAY_S = 60.9
WHOLE_SECONDS_FLOOR = 60.0


def _claim(app: Conn, worker_id: str = "w-1") -> Lease:
    lease = claim_next_job(app, worker_id, LEASE_S)
    assert lease is not None, "expected a claimable job"
    return lease


def _job(admin: Conn) -> UUID:
    return seed_jobs(admin, 1)[0].job_id


def test_every_claim_counts_an_attempt_so_a_crash_loop_is_bounded(
    admin_conn: Conn, app_conn: Conn
) -> None:
    job_id = _job(admin_conn)

    attempts = []
    for crash in range(CRASHES):
        attempts.append(_claim(app_conn, f"w-{crash}").attempt)
        force_expire(admin_conn, job_id)

    assert attempts == [1, 2, 3]
    assert job_row(admin_conn, job_id)["attempts"] == CRASHES
    assert count_events(admin_conn, job_id, "lease_lost") == CRASHES - 1  # the last claim is live
    assert [e["worker_id"] for e in job_events(admin_conn, job_id)] == ["w-0", "w-1"]


def test_the_lease_expiry_is_timezone_aware(admin_conn: Conn, app_conn: Conn) -> None:
    _job(admin_conn)

    lease = _claim(app_conn)

    assert lease.until.tzinfo is not None
    assert lease.until.utcoffset() is not None


def test_an_empty_error_message_is_stored_as_null(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _job(admin_conn)
    lease = _claim(app_conn)

    schedule_retry(
        app_conn,
        lease,
        JobError(ErrorClass.RATE_LIMITED, "http_429"),
        delay_s=1,
        refund_attempt=True,
        count_rate_limit_wait=True,
    )

    row = job_row(admin_conn, job_id)
    assert (row["last_error_code"], row["last_error_message"]) == ("http_429", None)
    assert job_events(admin_conn, job_id)[0]["message"] is None


def test_the_longest_allowed_delay_is_accepted(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _job(admin_conn)
    lease = _claim(app_conn)

    schedule_retry(
        app_conn,
        lease,
        JobError(ErrorClass.TRANSIENT, "http_500"),
        delay_s=MAX_DELAY_S,
        refund_attempt=False,
        count_rate_limit_wait=False,
    )

    wait = seconds_from_now(admin_conn, job_id, "next_run_at")
    assert abs(wait - MAX_DELAY_S) <= SECONDS_SLACK
    assert claim_next_job(app_conn, "w-2", LEASE_S) is None


def test_fractional_delays_are_kept(admin_conn: Conn, app_conn: Conn) -> None:
    job_id = _job(admin_conn)
    lease = _claim(app_conn)

    schedule_retry(
        app_conn,
        lease,
        JobError(ErrorClass.TRANSIENT, "http_500"),
        delay_s=FRACTIONAL_DELAY_S,
        refund_attempt=False,
        count_rate_limit_wait=False,
    )

    # More than the whole seconds can only be there if the fraction was kept, not truncated.
    wait = seconds_from_now(admin_conn, job_id, "next_run_at")
    assert WHOLE_SECONDS_FLOOR < wait <= FRACTIONAL_DELAY_S
