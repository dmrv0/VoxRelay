"""Task 2.4: a killed or frozen worker loses its job to another worker (R10), by real signals."""

import signal
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from tests.blocking import call_within
from tests.fakes.steps import FakeSteps
from tests.integration.pg_activity import claim_polls_seen, freeze_outside_a_transaction
from tests.integration.proc_util import spawn, worker_args
from tests.integration.queue_fixtures import (
    job_events,
    job_row,
    seconds_from_now,
    seed_jobs,
    wait_until,
)
from tests.integration.sqlutil import Conn
from tests.integration.worker_threads import run_until
from voxrelay.queue.claim import claim_next_job
from voxrelay.queue.model import Outcome, Step
from voxrelay.queue.worker import WorkerConfig, run_once

pytestmark = pytest.mark.db

MODULE = "tests.integration.worker_proc"
A_FLAGS: dict[str, Any] = {"lease_seconds": 3, "heartbeat_seconds": 0.5, "poll_seconds": 0.1}
B_CONFIG = WorkerConfig("w-b", lease_seconds=3, heartbeat_seconds=0.5, poll_seconds=0.05)
RUNNING_S = 15.0
DONE_S = 20.0
HEARTBEAT_PROOF_S = 1.5
MIN_REMAINING_S = 1.5
EXPIRY_S = 6.0
RUN_ONCE_S = 5.0
CONT_EXIT_S = 15.0
FIRST_POLL_S = 10.0
STEPS = 4
SECOND_TRY = 2


def _zero() -> float:
    return 0.0


def _running_under(admin: Conn, job_id: UUID, worker_id: str) -> Callable[[], bool]:
    def check() -> bool:
        row = job_row(admin, job_id)
        return bool(row["state"] == "running" and row["locked_by"] == worker_id)

    return check


def test_killed_worker_job_reclaimed(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    test_database: str,
    tmp_path: Path,
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    args = worker_args("w-a", sleeps=["transcribe=60"], **A_FLAGS)
    with spawn(MODULE, args, database=test_database, tmp_path=tmp_path, name="a") as a:
        wait_until(
            _running_under(admin_conn, job.job_id, "w-a"), timeout_s=RUNNING_S, what="w-a running"
        )
        before = job_row(admin_conn, job.job_id)
        time.sleep(HEARTBEAT_PROOF_S)
        assert job_row(admin_conn, job.job_id)["lease_until"] > before["lease_until"]

        a.send(signal.SIGKILL)

        assert a.wait_exit(RUN_ONCE_S) == -signal.SIGKILL
        row = job_row(admin_conn, job.job_id)
        assert (row["state"], row["lease_token"]) == ("running", before["lease_token"])
        assert seconds_from_now(admin_conn, job.job_id, "lease_until") >= MIN_REMAINING_S
        assert claim_next_job(app_conn, "w-probe", 3) is None  # a live lease is never taken
    steps = FakeSteps()

    run_until(
        connect_app,
        steps.registry(),
        B_CONFIG,
        lambda: job_row(admin_conn, job.job_id)["state"] == "done",
        what="w-b to finish the job",
        timeout_s=DONE_S,
    )

    events = job_events(admin_conn, job.job_id)
    lost = [e for e in events if e["outcome"] == "lease_lost"]
    assert len(lost) == 1
    assert (lost[0]["error_code"], lost[0]["worker_id"]) == ("lease_expired", "w-a")
    assert (lost[0]["step"], lost[0]["attempt"]) == ("transcribe", 1)
    oks = [e for e in events if e["outcome"] == "ok"]
    assert [e["step"] for e in oks] == ["transcribe", "mask", "extract", "crm_sync"]
    assert (oks[0]["attempt"], oks[0]["worker_id"]) == (SECOND_TRY, "w-b")
    assert all(e["worker_id"] != "w-a" for e in oks)
    assert steps.count(job.job_id, Step.TRANSCRIBE) == 1


def test_paused_worker_write_is_fenced(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    test_database: str,
    tmp_path: Path,
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    args = worker_args("w-a", sleeps=["transcribe=4"], exit_after=1, **A_FLAGS)
    steps = FakeSteps()
    with spawn(MODULE, args, database=test_database, tmp_path=tmp_path, name="a") as a:
        wait_until(
            _running_under(admin_conn, job.job_id, "w-a"), timeout_s=RUNNING_S, what="w-a running"
        )
        freeze_outside_a_transaction(a, admin_conn, test_database)
        wait_until(
            lambda: seconds_from_now(admin_conn, job.job_id, "lease_until") < 0,
            timeout_s=EXPIRY_S,
            what="the frozen worker's lease to expire",
        )

        outcome = call_within(
            RUN_ONCE_S,
            lambda: run_once(app_conn, connect_app, steps.registry(), B_CONFIG, rand=_zero),
        )

        assert outcome is not None
        assert outcome.outcome is Outcome.OK
        row = job_row(admin_conn, job.job_id)
        assert (row["step"], row["state"]) == ("mask", "queued")
        a.send(signal.SIGCONT)
        assert a.wait_exit(CONT_EXIT_S) == 0
        assert a.count_event("job.lease_lost") == 1
    row = job_row(admin_conn, job.job_id)
    assert (row["step"], row["state"]) == ("mask", "queued")
    events = job_events(admin_conn, job.job_id)
    oks = [e for e in events if e["outcome"] == "ok"]
    assert [(e["step"], e["worker_id"], e["attempt"]) for e in oks] == [
        ("transcribe", "w-b", SECOND_TRY)
    ]
    lost = [(e["error_code"], e["worker_id"]) for e in events if e["outcome"] == "lease_lost"]
    assert lost == [("lease_expired", "w-a"), ("lease_lost", "w-a")]


def test_kill_during_idle_poll_loses_nothing(
    admin_conn: Conn, connect_app: Callable[[], Conn], test_database: str, tmp_path: Path
) -> None:
    with spawn(
        MODULE, worker_args("w-a", **A_FLAGS), database=test_database, tmp_path=tmp_path
    ) as a:
        a.wait_for_event("worker.started", RUNNING_S)
        wait_until(
            lambda: claim_polls_seen(admin_conn, test_database) >= 1,
            timeout_s=FIRST_POLL_S,
            what="the worker's first claim poll",
        )
        a.send(signal.SIGKILL)
        assert a.wait_exit(RUN_ONCE_S) == -signal.SIGKILL
    job = seed_jobs(admin_conn, 1)[0]

    run_until(
        connect_app,
        FakeSteps().registry(),
        B_CONFIG,
        lambda: job_row(admin_conn, job.job_id)["state"] == "done",
        what="w-b to drain the job",
        timeout_s=DONE_S,
    )

    events = job_events(admin_conn, job.job_id)
    assert [e for e in events if e["outcome"] == "lease_lost"] == []
    assert len(events) == STEPS
