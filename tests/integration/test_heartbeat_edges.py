"""Task 2.1 (builder): `LeaseKeeper` when the database itself is unreachable for a while."""

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import psycopg
import pytest
from psycopg import errors

from tests.integration.probes import LogProbe
from tests.integration.queue_fixtures import job_row, logged, seed_jobs, take_over, wait_until
from tests.integration.sqlutil import Conn, scalar
from voxrelay.queue.claim import claim_next_job, heartbeat
from voxrelay.queue.heartbeat import LeaseKeeper
from voxrelay.queue.model import Lease

pytestmark = pytest.mark.db

KEEPER_LEASE_S = 30
INTERVAL_S = 0.1
DEADLINE_S = 10.0
FAILED_CONNECTS = 2
FIRST_CONNECT = 1
LOCK_DEADLINE_S = 6.0
LOCK_ROW = "SELECT 1 FROM jobs WHERE id = %s FOR UPDATE"


def _claim(app: Conn) -> Lease:
    lease = claim_next_job(app, "w-1", KEEPER_LEASE_S)
    assert lease is not None
    return lease


def test_lease_keeper_keeps_trying_while_reconnects_fail(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    log_probe: LogProbe,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    lease = _claim(app_conn)
    thread_errors: list[Any] = []
    monkeypatch.setattr(threading, "excepthook", thread_errors.append)
    calls: list[int] = []
    pids: list[int] = []

    def flaky_connect() -> Conn:
        calls.append(len(calls) + 1)
        if FIRST_CONNECT < calls[-1] <= FIRST_CONNECT + FAILED_CONNECTS:
            raise psycopg.OperationalError("synthetic: database unreachable")
        conn = connect_app()
        pids.append(conn.info.backend_pid)
        return conn

    with LeaseKeeper(
        flaky_connect, lease, lease_seconds=KEEPER_LEASE_S, interval_s=INTERVAL_S
    ) as keeper:
        # Kill the first session: the next beat fails, then two reconnects fail, then one works.
        assert scalar(admin_conn, "SELECT pg_terminate_backend(%s)", (pids[0],)) is True
        wait_until(
            lambda: len(pids) > FIRST_CONNECT,
            timeout_s=DEADLINE_S,
            what="a successful reconnect after failed ones",
        )
        before = job_row(admin_conn, job.job_id)["lease_until"]
        wait_until(
            lambda: job_row(admin_conn, job.job_id)["lease_until"] > before,
            timeout_s=DEADLINE_S,
            what="a heartbeat on the recovered connection",
        )
        lost = keeper.lost

    failures = logged(log_probe, "lease.heartbeat_failed")
    assert len(failures) >= 1 + FAILED_CONNECTS  # the dropped session and each failed reconnect
    assert {entry["error_class"] for entry in failures} <= {"OperationalError", "AdminShutdown"}
    assert lost is False
    assert thread_errors == []
    assert len(calls) == FIRST_CONNECT + FAILED_CONNECTS + 1


def test_lease_keeper_logs_no_token_and_no_error_text_when_a_beat_fails(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    log_probe: LogProbe,
) -> None:
    seed_jobs(admin_conn, 1)
    lease = _claim(app_conn)
    pids: list[int] = []

    def tracked_connect() -> Conn:
        conn = connect_app()
        pids.append(conn.info.backend_pid)
        return conn

    with LeaseKeeper(tracked_connect, lease, lease_seconds=KEEPER_LEASE_S, interval_s=INTERVAL_S):
        scalar(admin_conn, "SELECT pg_terminate_backend(%s)", (pids[0],))
        wait_until(
            lambda: bool(log_probe.by_event("lease.heartbeat_failed")),
            timeout_s=DEADLINE_S,
            what="the failed beat to be logged",
        )

    dump = log_probe.dump()
    assert str(lease.token) not in dump
    assert "terminating connection" not in dump  # server text is never logged, only the type


def test_heartbeat_gives_up_on_a_row_lock_instead_of_hanging(
    admin_conn: Conn, app_conn: Conn
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    lease = _claim(app_conn)
    started = time.monotonic()

    with ThreadPoolExecutor(max_workers=1) as pool, admin_conn.transaction():
        admin_conn.execute(LOCK_ROW, (job.job_id,))  # what a fenced advance holds mid-commit
        future = pool.submit(heartbeat, app_conn, lease, KEEPER_LEASE_S)
        with pytest.raises(errors.LockNotAvailable):
            future.result(timeout=LOCK_DEADLINE_S)

    assert time.monotonic() - started < LOCK_DEADLINE_S


def test_lease_keeper_reports_a_held_row_lock_and_recovers_when_it_is_released(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    log_probe: LogProbe,
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    lease = _claim(app_conn)

    with LeaseKeeper(
        connect_app, lease, lease_seconds=KEEPER_LEASE_S, interval_s=INTERVAL_S
    ) as keeper:
        with admin_conn.transaction():
            admin_conn.execute(LOCK_ROW, (job.job_id,))
            wait_until(
                lambda: bool(log_probe.by_event("lease.heartbeat_failed")),
                timeout_s=LOCK_DEADLINE_S,
                what="a heartbeat to give up on the locked row",
            )
        before = job_row(admin_conn, job.job_id)["lease_until"]
        wait_until(
            lambda: job_row(admin_conn, job.job_id)["lease_until"] > before,
            timeout_s=DEADLINE_S,
            what="a heartbeat once the lock is gone",
        )
        lost = keeper.lost

    failure = logged(log_probe, "lease.heartbeat_failed")[0]
    assert failure["error_class"] == "LockNotAvailable"
    assert failure["recording_id"] == str(lease.recording_id)
    assert lost is False


def test_keeper_log_lines_name_the_recording(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    log_probe: LogProbe,
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    lease = _claim(app_conn)

    with LeaseKeeper(
        connect_app, lease, lease_seconds=KEEPER_LEASE_S, interval_s=INTERVAL_S
    ) as keeper:
        take_over(admin_conn, app_conn, job.job_id, "w-b")
        wait_until(lambda: keeper.lost, timeout_s=DEADLINE_S, what="the keeper to notice")

    record = logged(log_probe, "lease.lost")[0]
    assert record["recording_id"] == str(lease.recording_id)
