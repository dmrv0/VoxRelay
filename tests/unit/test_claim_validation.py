"""Task 2.1 (builder): argument checks and value hygiene of the queue module, no database."""

import math
from datetime import UTC, datetime
from typing import cast
from unittest.mock import MagicMock
from uuid import uuid4

import psycopg
import pytest
from psycopg.rows import TupleRow

from voxrelay.queue.claim import (
    DEFAULT_LEASE_SECONDS,
    MAX_DELAY_S,
    MAX_LEASE_SECONDS,
    LeaseLost,
    heartbeat,
    schedule_retry,
    validate_lease_seconds,
)
from voxrelay.queue.heartbeat import LeaseKeeper
from voxrelay.queue.model import ErrorClass, JobError, Lease, Step

ERROR = JobError(ErrorClass.TRANSIENT, "http_500", "http status=500")
SECRET_FRAGMENT = "c0ffee"  # noqa: S105 - a marker that must never appear in a message


def _lease() -> Lease:
    return Lease(
        job_id=uuid4(),
        tenant_id="demo",
        recording_id=uuid4(),
        step=Step.MASK,
        attempt=1,
        rate_limited_waits=0,
        token=uuid4(),
        until=datetime.now(UTC),
        worker_id="w-1",
    )


def _untouched_conn() -> psycopg.Connection[TupleRow]:
    return cast("psycopg.Connection[TupleRow]", MagicMock(spec=psycopg.Connection))


@pytest.mark.parametrize("delay_s", [-0.1, math.nan, math.inf, MAX_DELAY_S + 1, 1e300])
def test_schedule_retry_rejects_a_bad_delay_before_any_sql(delay_s: float) -> None:
    conn = _untouched_conn()

    with pytest.raises(ValueError, match="delay"):
        schedule_retry(
            conn,
            _lease(),
            ERROR,
            delay_s=delay_s,
            refund_attempt=False,
            count_rate_limit_wait=False,
        )

    assert cast(MagicMock, conn).method_calls == []


@pytest.mark.parametrize("lease_seconds", [0, -1, MAX_LEASE_SECONDS + 1, True, 1.5])
def test_heartbeat_rejects_a_bad_lease_length_before_any_sql(lease_seconds: object) -> None:
    conn = _untouched_conn()

    with pytest.raises(ValueError, match="lease"):
        heartbeat(conn, _lease(), cast(int, lease_seconds))

    assert cast(MagicMock, conn).method_calls == []


def test_the_lease_token_is_not_in_repr_or_the_lost_message() -> None:
    lease = _lease()
    error = LeaseLost(lease.job_id)

    assert str(lease.token) not in repr(lease)
    assert str(lease.token) not in repr(error)
    assert str(error) == "lease lost"
    assert error.job_id == lease.job_id


def test_a_rejected_job_error_never_echoes_the_bad_value() -> None:
    with pytest.raises(ValueError) as excinfo:
        JobError(ErrorClass.PERMANENT, f"bad {SECRET_FRAGMENT}")
    with pytest.raises(ValueError) as long_message:
        JobError(ErrorClass.PERMANENT, "ok_code", SECRET_FRAGMENT * 100)

    assert SECRET_FRAGMENT not in str(excinfo.value)
    assert SECRET_FRAGMENT not in str(long_message.value)


def _never_connect() -> psycopg.Connection[TupleRow]:
    raise AssertionError("a keeper must not connect before it is entered")


@pytest.mark.parametrize(
    ("lease_seconds", "interval_s"),
    [
        (MAX_LEASE_SECONDS + 1, 1.0),
        (0, 1.0),
        (True, 0.5),  # bool is an int in Python, but not a duration
        (1.5, 0.5),
        ("10", 1.0),
        (10, math.nan),
        (10, 10.0),
        (10, 0.0),
    ],
)
def test_lease_keeper_rejects_an_unusable_lease_or_interval(
    lease_seconds: object, interval_s: float
) -> None:
    with pytest.raises(ValueError, match=r"heartbeat|lease"):
        LeaseKeeper(
            _never_connect,
            _lease(),
            lease_seconds=cast(int, lease_seconds),
            interval_s=interval_s,
        )


@pytest.mark.parametrize("lease_seconds", [1, DEFAULT_LEASE_SECONDS, MAX_LEASE_SECONDS])
def test_validate_lease_seconds_accepts_whole_seconds_in_range(lease_seconds: int) -> None:
    validate_lease_seconds(lease_seconds)


@pytest.mark.parametrize("lease_seconds", [0, -1, MAX_LEASE_SECONDS + 1, True, False, 1.5, "30"])
def test_validate_lease_seconds_rejects_everything_else(lease_seconds: object) -> None:
    with pytest.raises(ValueError, match="lease"):
        validate_lease_seconds(cast(int, lease_seconds))


def test_lease_keeper_accepts_the_longest_lease() -> None:
    keeper = LeaseKeeper(_never_connect, _lease(), lease_seconds=MAX_LEASE_SECONDS, interval_s=1.0)

    assert keeper.lost is False
    keeper.check()
