"""Task 2.3 (builder's addition): a second SIGTERM while the step runs changes nothing."""

import signal
import time
from pathlib import Path
from typing import Any

import pytest

from tests.integration.proc_util import spawn, worker_args
from tests.integration.queue_fixtures import job_events, job_row, seed_jobs, wait_until
from tests.integration.sqlutil import Conn

pytestmark = pytest.mark.db

START_S = 10.0
EXIT_S = 10.0
SECOND_SIGNAL_DELAY_S = 0.2
ARGS: dict[str, Any] = {"lease_seconds": 5, "heartbeat_seconds": 1.0, "poll_seconds": 0.1}


def test_second_sigterm_mid_step_still_finishes_the_step_and_exits_zero(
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
        time.sleep(SECOND_SIGNAL_DELAY_S)
        child.send(signal.SIGTERM)

        assert child.wait_exit(EXIT_S) == 0
        assert child.count_event("job.claimed") == 1
    row = job_row(admin_conn, job.job_id)
    assert (row["step"], row["state"]) == ("mask", "queued")
    events = job_events(admin_conn, job.job_id)
    assert [(e["outcome"], e["step"]) for e in events] == [("ok", "transcribe")]
