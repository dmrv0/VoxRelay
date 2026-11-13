"""Task 2.1: `claim_next_job` (SKIP LOCKED, leases, reclaim, argument checks) against Postgres."""

import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import timedelta
from typing import Any, cast
from unittest.mock import MagicMock
from uuid import UUID

import psycopg
import pytest
from psycopg import errors
from psycopg.pq import TransactionStatus

from tests.integration.queue_fixtures import (
    count_jobs,
    db_now,
    force_expire,
    insert_job,
    job_events,
    job_row,
    seed_jobs,
    wait_until,
)
from tests.integration.sqlutil import Conn, insert_recording, scalar
from voxrelay.db.tenancy import TenantContextError, tenant_tx
from voxrelay.queue.claim import (
    DEFAULT_LEASE_SECONDS,
    MAX_LEASE_SECONDS,
    WORKER_ID_RE,
    advance,
    claim_next_job,
)
from voxrelay.queue.model import Lease, Step

pytestmark = pytest.mark.db

LEASE_S = 30
SECOND_TRY = 2
THREADS = 16
PARALLEL_JOBS = 50
STEPS_PER_JOB = 4
TOTAL_STEPS = PARALLEL_JOBS * STEPS_PER_JOB
DEADLINE_S = 60
SQLSTATE_INVALID_PARAMETER = "22023"
MAX_WORKER_ID = 128
EXPECTED_MAX_LEASE = 3600
CLOCK_SLACK_S = 2
FUTURE_HOUR = timedelta(hours=1)
PAST_SECOND = timedelta(seconds=-1)

BAD_ARGUMENTS: list[tuple[str, Any]] = [
    ("", LEASE_S),
    ("a" * (MAX_WORKER_ID + 1), LEASE_S),
    ("w 1", LEASE_S),
    ("w-1\n", LEASE_S),
    ("w/1", LEASE_S),
    ("w-1", 0),
    ("w-1", -5),
    ("w-1", MAX_LEASE_SECONDS + 1),
    ("w-1", True),
    ("w-1", 1.5),
    ("w-1", "30"),
]


def _claim(conn: Conn, worker_id: str = "w-1", lease_seconds: int = LEASE_S) -> Lease:
    lease = claim_next_job(conn, worker_id, lease_seconds)
    assert lease is not None, "expected a claimable job"
    return lease


def test_claim_constants_and_worker_id_pattern() -> None:
    assert DEFAULT_LEASE_SECONDS == LEASE_S
    assert MAX_LEASE_SECONDS == EXPECTED_MAX_LEASE
    for good in ("w-1", "host.name:7_x-3", "a" * MAX_WORKER_ID):
        assert WORKER_ID_RE.match(good), good
    for bad in ("", "w 1", "w-1\n", "a" * (MAX_WORKER_ID + 1), "wé"):
        assert WORKER_ID_RE.match(bad) is None, bad


def test_claim_returns_none_when_queue_empty(app_conn: Conn) -> None:
    assert claim_next_job(app_conn, "w-1", LEASE_S) is None


def test_claim_sets_running_lease(admin_conn: Conn, app_conn: Conn) -> None:
    job = seed_jobs(admin_conn, 1)[0]

    lease = _claim(app_conn, "w-1", LEASE_S)

    assert lease.job_id == job.job_id
    assert lease.recording_id == job.recording_id
    assert lease.tenant_id == "demo"
    assert lease.step is Step.TRANSCRIBE
    assert lease.attempt == 1
    assert lease.rate_limited_waits == 0
    assert lease.worker_id == "w-1"
    expected_until = db_now(admin_conn) + timedelta(seconds=LEASE_S)
    assert abs((lease.until - expected_until).total_seconds()) <= CLOCK_SLACK_S
    row = job_row(admin_conn, job.job_id)
    assert row["state"] == "running"
    assert row["locked_by"] == "w-1"
    assert row["lease_token"] == lease.token
    assert row["lease_until"] == lease.until
    assert row["attempts"] == 1


def test_claim_accepts_boundary_arguments(app_conn: Conn) -> None:
    assert claim_next_job(app_conn, "a" * MAX_WORKER_ID, 1) is None
    assert claim_next_job(app_conn, "host-01.x_y:z", MAX_LEASE_SECONDS) is None


def test_claim_needs_no_tenant_context_and_crosses_tenants(
    admin_conn: Conn, app_conn: Conn
) -> None:
    seed_jobs(admin_conn, 2, tenants=("demo", "acme"))
    assert scalar(app_conn, "SELECT current_setting('app.tenant_id', true)") in ("", None)

    claimed = [_claim(app_conn, "w-1"), _claim(app_conn, "w-1")]

    assert {lease.tenant_id for lease in claimed} == {"demo", "acme"}
    assert claim_next_job(app_conn, "w-1", LEASE_S) is None


def test_claim_skips_future_retry_wait_failed_and_done(admin_conn: Conn, app_conn: Conn) -> None:
    retry_rec = insert_recording(admin_conn, "demo", "call_001")
    failed_rec = insert_recording(admin_conn, "demo", "call_002")
    done_rec = insert_recording(admin_conn, "demo", "call_003")
    retry_job = insert_job(
        admin_conn, "demo", retry_rec, state="retry_wait", next_run_at=FUTURE_HOUR
    )
    insert_job(admin_conn, "demo", failed_rec, state="failed", step="mask")
    insert_job(admin_conn, "demo", done_rec, state="done", step="done")

    assert claim_next_job(app_conn, "w-1", LEASE_S) is None

    admin_conn.execute(
        "UPDATE jobs SET next_run_at = now() - interval '1 second' WHERE id = %s", (retry_job,)
    )
    assert _claim(app_conn).job_id == retry_job
    assert claim_next_job(app_conn, "w-1", LEASE_S) is None


def test_claim_order_is_fifo_by_next_run_at(admin_conn: Conn, app_conn: Conn) -> None:
    recordings = [insert_recording(admin_conn, "demo", f"call_{n}") for n in range(3)]
    offsets = [timedelta(seconds=-1), timedelta(seconds=-3), timedelta(seconds=-2)]
    jobs = [
        insert_job(admin_conn, "demo", recording, next_run_at=offset)
        for recording, offset in zip(recordings, offsets, strict=True)
    ]

    claimed = [_claim(app_conn).job_id for _ in range(3)]

    assert claimed == [jobs[1], jobs[2], jobs[0]]


@pytest.mark.parametrize("tenant", ["demo", "acme"])
def test_live_lease_not_reclaimed_expired_lease_is(
    admin_conn: Conn, app_conn: Conn, tenant: str
) -> None:
    job = seed_jobs(admin_conn, 1, tenants=(tenant,))[0]
    first = _claim(app_conn, "w-1", LEASE_S)
    assert claim_next_job(app_conn, "w-2", LEASE_S) is None

    force_expire(admin_conn, job.job_id)
    second = _claim(app_conn, "w-2", LEASE_S)

    assert second.job_id == first.job_id
    assert second.token != first.token
    assert second.attempt == SECOND_TRY
    assert second.worker_id == "w-2"
    assert job_row(admin_conn, job.job_id)["locked_by"] == "w-2"
    (event,) = job_events(admin_conn, job.job_id)
    assert event["tenant_id"] == tenant
    assert event["outcome"] == "lease_lost"
    assert event["error_code"] == "lease_expired"
    assert event["worker_id"] == "w-1"
    assert event["attempt"] == 1
    assert event["step"] == "transcribe"


def test_claim_does_not_write_events_for_a_normal_claim(admin_conn: Conn, app_conn: Conn) -> None:
    job = seed_jobs(admin_conn, 1)[0]

    _claim(app_conn)

    assert job_events(admin_conn, job.job_id) == []


@pytest.mark.parametrize(("worker_id", "lease_seconds"), BAD_ARGUMENTS)
def test_claim_rejects_bad_arguments(
    admin_conn: Conn, app_conn: Conn, worker_id: str, lease_seconds: Any
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    before = job_row(admin_conn, job.job_id)
    fake = MagicMock(spec=psycopg.Connection)
    fake.info.transaction_status = TransactionStatus.IDLE

    with pytest.raises(ValueError):
        claim_next_job(cast("Conn", fake), worker_id, lease_seconds)
    with pytest.raises(ValueError):
        claim_next_job(app_conn, worker_id, lease_seconds)

    assert fake.method_calls == []  # rejected before any SQL
    assert job_row(admin_conn, job.job_id) == before
    assert job_events(admin_conn, job.job_id) == []


@pytest.mark.parametrize(
    "statement", ["SELECT * FROM claim_next_job('', 30)", "SELECT * FROM claim_next_job('w', 0)"]
)
def test_claim_function_validates_its_own_arguments(app_conn: Conn, statement: str) -> None:
    with pytest.raises(errors.InvalidParameterValue) as excinfo:
        app_conn.execute(statement)

    assert excinfo.value.sqlstate == SQLSTATE_INVALID_PARAMETER


def test_claim_requires_idle_connection(admin_conn: Conn, app_conn: Conn) -> None:
    job = seed_jobs(admin_conn, 1)[0]

    with app_conn.transaction(), pytest.raises(TenantContextError):
        claim_next_job(app_conn, "w-1", LEASE_S)

    assert job_row(admin_conn, job.job_id)["state"] == "queued"


def _claim_until_empty(
    connect: Callable[[], Conn], barrier: threading.Barrier, collected: list[Lease]
) -> int:
    conn = connect()
    barrier.wait(timeout=DEADLINE_S)
    mine = 0
    while (lease := claim_next_job(conn, "w-par", LEASE_S)) is not None:
        collected.append(lease)
        mine += 1
    return mine


def test_parallel_claims_never_overlap(admin_conn: Conn, connect_app: Callable[[], Conn]) -> None:
    seed_jobs(admin_conn, PARALLEL_JOBS, tenants=("demo", "acme"))
    barrier = threading.Barrier(THREADS)
    collected: list[Lease] = []

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        futures = [
            pool.submit(_claim_until_empty, connect_app, barrier, collected) for _ in range(THREADS)
        ]
        per_thread = [future.result(timeout=DEADLINE_S) for future in futures]

    assert sum(per_thread) == PARALLEL_JOBS
    assert len(collected) == PARALLEL_JOBS
    assert len({lease.job_id for lease in collected}) == PARALLEL_JOBS
    assert len({lease.token for lease in collected}) == PARALLEL_JOBS
    assert count_jobs(admin_conn, "running") == PARALLEL_JOBS
    assert count_jobs(admin_conn) == PARALLEL_JOBS


def _claim_and_advance(
    connect: Callable[[], Conn],
    barrier: threading.Barrier,
    stop: threading.Event,
    seen: list[tuple[UUID, Step]],
) -> None:
    conn = connect()
    barrier.wait(timeout=DEADLINE_S)
    while not stop.is_set():
        lease = claim_next_job(conn, "w-par", LEASE_S)
        if lease is None:
            time.sleep(0.005)
            continue
        with tenant_tx(conn, lease.tenant_id) as tx:
            advance(tx, lease, duration_ms=1)
        seen.append((lease.job_id, lease.step))


def _fail_fast(futures: list[Future[None]]) -> None:
    for future in futures:
        if future.done():
            future.result()  # a worker thread died: surface its error now


def test_parallel_claim_and_advance_each_step_once(
    admin_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_jobs(admin_conn, PARALLEL_JOBS, tenants=("demo", "acme"))
    barrier = threading.Barrier(THREADS)
    stop = threading.Event()
    seen: list[tuple[UUID, Step]] = []

    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        futures = [
            pool.submit(_claim_and_advance, connect_app, barrier, stop, seen)
            for _ in range(THREADS)
        ]

        def all_done() -> bool:
            _fail_fast(futures)
            return count_jobs(admin_conn, "done") == PARALLEL_JOBS

        try:
            wait_until(all_done, timeout_s=DEADLINE_S, what="all jobs done")
        finally:
            stop.set()
        for future in futures:
            future.result(timeout=DEADLINE_S)

    assert len(seen) == TOTAL_STEPS
    assert len(set(seen)) == TOTAL_STEPS
    assert set(Counter(job_id for job_id, _ in seen).values()) == {STEPS_PER_JOB}
    assert scalar(admin_conn, "SELECT count(*) FROM job_events WHERE outcome = 'ok'") == TOTAL_STEPS
