"""Task 2.1: heartbeat and `LeaseKeeper` (Review Focus 2: a long step must not lose its lease)."""

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tests.integration.probes import LogProbe
from tests.integration.queue_fixtures import (
    job_row,
    logged,
    seconds_from_now,
    seed_jobs,
    take_over,
    wait_until,
)
from tests.integration.sqlutil import Conn, scalar
from voxrelay.queue.claim import LeaseLost, claim_next_job, heartbeat
from voxrelay.queue.heartbeat import DEFAULT_HEARTBEAT_SECONDS, LeaseKeeper
from voxrelay.queue.model import Lease

pytestmark = pytest.mark.db

SHORT_LEASE_S = 1
KEEPER_LEASE_S = 30
HOLD_S = 3.0
EXPECTED_DEFAULT_INTERVAL_S = 10.0
DEADLINE_S = 5.0
FIRST_PLUS_RECONNECT = 2


def _claim(app: Conn, worker_id: str, lease_seconds: int) -> Lease:
    lease = claim_next_job(app, worker_id, lease_seconds)
    assert lease is not None, "expected a claimable job"
    return lease


def test_default_heartbeat_interval() -> None:
    assert DEFAULT_HEARTBEAT_SECONDS == EXPECTED_DEFAULT_INTERVAL_S


def test_heartbeat_extends_lease(admin_conn: Conn, app_conn: Conn) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    lease = _claim(app_conn, "w-1", 2)
    time.sleep(0.05)

    until = heartbeat(app_conn, lease, 2)

    assert until > lease.until
    assert job_row(admin_conn, job.job_id)["lease_until"] == until
    assert job_row(admin_conn, job.job_id)["lease_token"] == lease.token


def test_heartbeat_keeps_lease_during_long_step(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    lease = _claim(app_conn, "w-1", SHORT_LEASE_S)
    stop = threading.Event()

    def thief() -> list[Lease]:
        conn = connect_app()
        taken: list[Lease] = []
        while not stop.is_set():
            got = claim_next_job(conn, "w-thief", SHORT_LEASE_S)
            if got is not None:
                taken.append(got)
            time.sleep(0.1)
        return taken

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(thief)
        with LeaseKeeper(
            connect_app, lease, lease_seconds=SHORT_LEASE_S, interval_s=0.25
        ) as keeper:
            time.sleep(HOLD_S)
            lost = keeper.lost
        stop.set()
        taken = future.result(timeout=DEADLINE_S)

    assert taken == []
    assert lost is False
    assert job_row(admin_conn, job.job_id)["lease_token"] == lease.token


def test_without_heartbeat_job_is_reclaimed(admin_conn: Conn, app_conn: Conn) -> None:
    seed_jobs(admin_conn, 1)
    first = _claim(app_conn, "w-1", SHORT_LEASE_S)

    time.sleep(1.5)

    second = _claim(app_conn, "w-2", SHORT_LEASE_S)
    assert second.job_id == first.job_id
    assert second.token != first.token


def test_lease_keeper_flags_loss(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], log_probe: LogProbe
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    lease = _claim(app_conn, "w-a", KEEPER_LEASE_S)

    with LeaseKeeper(connect_app, lease, lease_seconds=KEEPER_LEASE_S, interval_s=0.2) as keeper:
        assert keeper.lost is False
        keeper.check()
        take_over(admin_conn, app_conn, job.job_id, "w-b")
        wait_until(lambda: keeper.lost, timeout_s=2.0, what="the keeper to notice the takeover")
        with pytest.raises(LeaseLost) as excinfo:
            keeper.check()

    assert excinfo.value.job_id == lease.job_id
    records = logged(log_probe, "lease.lost")
    assert records, "the keeper must log lease.lost"
    record = records[0]
    assert record["job_id"] == str(lease.job_id)
    assert record["tenant_id"] == "demo"
    assert record["step"] == "transcribe"
    assert record["attempt"] == 1
    assert str(lease.token) not in log_probe.dump()


def test_lease_keeper_reconnects_after_db_error(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    log_probe: LogProbe,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    lease = _claim(app_conn, "w-1", KEEPER_LEASE_S)
    pids: list[int] = []
    thread_errors: list[Any] = []
    monkeypatch.setattr(threading, "excepthook", thread_errors.append)

    def tracked_connect() -> Conn:
        conn = connect_app()
        pids.append(conn.info.backend_pid)
        return conn

    with LeaseKeeper(
        tracked_connect, lease, lease_seconds=KEEPER_LEASE_S, interval_s=0.2
    ) as keeper:
        assert pids, "the keeper must open its own connection on __enter__"
        assert scalar(admin_conn, "SELECT pg_terminate_backend(%s)", (pids[0],)) is True
        wait_until(
            lambda: len(pids) >= FIRST_PLUS_RECONNECT,
            timeout_s=DEADLINE_S,
            what="the keeper to reconnect",
        )
        after_reconnect = job_row(admin_conn, job.job_id)["lease_until"]
        wait_until(
            lambda: job_row(admin_conn, job.job_id)["lease_until"] > after_reconnect,
            timeout_s=DEADLINE_S,
            what="a heartbeat on the new connection",
        )
        lost = keeper.lost

    failures = logged(log_probe, "lease.heartbeat_failed")
    assert failures, "the dropped connection must be logged"
    assert all(isinstance(entry["error_class"], str) for entry in failures)
    assert lost is False
    assert thread_errors == []
    assert seconds_from_now(admin_conn, job.job_id, "lease_until") > 0


@pytest.mark.parametrize("interval_s", [0, -1, KEEPER_LEASE_S, KEEPER_LEASE_S + 1])
def test_lease_keeper_rejects_bad_interval(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], interval_s: float
) -> None:
    seed_jobs(admin_conn, 1)
    lease = _claim(app_conn, "w-1", KEEPER_LEASE_S)

    with pytest.raises(ValueError):
        LeaseKeeper(connect_app, lease, lease_seconds=KEEPER_LEASE_S, interval_s=interval_s)


def test_lease_keeper_validates_and_cleans_up(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_jobs(admin_conn, 1)
    lease = _claim(app_conn, "w-1", KEEPER_LEASE_S)
    opened: list[Conn] = []
    threads_before = threading.active_count()

    def tracked_connect() -> Conn:
        conn = connect_app()
        opened.append(conn)
        return conn

    with LeaseKeeper(tracked_connect, lease, lease_seconds=KEEPER_LEASE_S, interval_s=0.1):
        assert threading.active_count() == threads_before + 1
        assert [conn.closed for conn in opened] == [False]
        assert opened[0] is not app_conn

    assert threading.active_count() == threads_before
    assert [conn.closed for conn in opened] == [True]


def test_lease_keeper_cleans_up_when_the_body_raises(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_jobs(admin_conn, 1)
    lease = _claim(app_conn, "w-1", KEEPER_LEASE_S)
    opened: list[Conn] = []
    threads_before = threading.active_count()

    def tracked_connect() -> Conn:
        conn = connect_app()
        opened.append(conn)
        return conn

    with (
        pytest.raises(RuntimeError, match="body failed"),
        LeaseKeeper(tracked_connect, lease, lease_seconds=KEEPER_LEASE_S, interval_s=0.1),
    ):
        raise RuntimeError("body failed")

    assert threading.active_count() == threads_before
    assert [conn.closed for conn in opened] == [True]
