"""Task 2.3: graceful SIGTERM of a real worker process (idle, mid-step, and the CLI command)."""

import signal
from pathlib import Path
from typing import Any

import pytest

from tests.integration.proc_util import spawn, worker_args
from tests.integration.queue_fixtures import job_events, job_row, seed_jobs, wait_until
from tests.integration.sqlutil import Conn
from tests.integration.transcribe_fixtures import TEST_KEY_B64

pytestmark = pytest.mark.db

START_S = 10.0
IDLE_EXIT_S = 5.0
MID_STEP_EXIT_S = 10.0
ARGS: dict[str, Any] = {"lease_seconds": 5, "heartbeat_seconds": 1.0, "poll_seconds": 0.1}


def test_sigterm_while_idle_exits_zero(test_database: str, tmp_path: Path) -> None:
    with spawn(
        "tests.integration.worker_proc",
        worker_args("w-sig", **ARGS),
        database=test_database,
        tmp_path=tmp_path,
    ) as child:
        child.wait_for_event("worker.started", START_S)

        child.send(signal.SIGTERM)

        assert child.wait_exit(IDLE_EXIT_S) == 0
        assert child.count_event("worker.stopped") == 1


def test_sigterm_mid_step_finishes_step_then_exits(
    admin_conn: Conn, test_database: str, tmp_path: Path
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    args = worker_args("w-sig", sleeps=["transcribe=2"], **ARGS)
    with spawn(
        "tests.integration.worker_proc", args, database=test_database, tmp_path=tmp_path
    ) as child:
        wait_until(
            lambda: job_row(admin_conn, job.job_id)["state"] == "running",
            timeout_s=START_S,
            what="the step to start",
        )

        child.send(signal.SIGTERM)

        assert child.wait_exit(MID_STEP_EXIT_S) == 0
        assert child.count_event("job.claimed") == 1  # nothing claimed after the signal
    row = job_row(admin_conn, job.job_id)
    assert (row["step"], row["state"]) == ("mask", "queued")
    events = job_events(admin_conn, job.job_id)
    assert [(e["outcome"], e["step"]) for e in events] == [("ok", "transcribe")]


def test_cli_worker_exits_on_sigterm(test_database: str, tmp_path: Path) -> None:
    with spawn(
        "voxrelay.cli",
        ["worker", "--poll-seconds", "0.1"],
        database=test_database,
        tmp_path=tmp_path,
        env={"STT_PROVIDER": "fake", "TRANSCRIPT_KEY": TEST_KEY_B64},
    ) as child:
        child.wait_for_event("worker.started", START_S)

        child.send(signal.SIGTERM)

        assert child.wait_exit(IDLE_EXIT_S) == 0
