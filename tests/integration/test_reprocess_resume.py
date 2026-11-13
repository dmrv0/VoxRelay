"""Task 2.4: reprocess resumes at the failed step and never repeats earlier steps (R9)."""

import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from uuid import UUID

import pytest

from tests.cli_util import run_cli
from tests.fakes.steps import FakeSteps
from tests.integration.queue_fixtures import (
    count_jobs,
    job_events,
    job_row,
    seed_jobs,
)
from tests.integration.sqlutil import Conn, scalar
from tests.integration.worker_threads import run_until
from tests.support import manifest_entry, write_audio, write_manifest
from voxrelay.queue.errors import PermanentError, TransientError
from voxrelay.queue.model import WORK_STEPS, Step
from voxrelay.queue.worker import WorkerConfig

pytestmark = pytest.mark.db

CONFIG = WorkerConfig("w-1", lease_seconds=3, heartbeat_seconds=0.5, poll_seconds=0.05)
EXIT_OK = 0
JOBS = 3
TWICE = 2
EXHAUSTING_FAILURES = 6
MAX_ATTEMPTS = 6
IDLE_PASS_S = 1.0


def _state(admin: Conn, job_id: UUID, state: str) -> Callable[[], bool]:
    return lambda: bool(job_row(admin, job_id)["state"] == state)


def test_reprocess_crm_failure_does_not_call_stt(
    admin_conn: Conn,
    connect_app: Callable[[], Conn],
    cli_env: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    steps.fail(Step.CRM_SYNC, PermanentError("http_422"))

    run_until(
        connect_app,
        steps.registry(),
        CONFIG,
        _state(admin_conn, job.job_id, "failed"),
        what="failed",
    )

    assert [steps.count(job.job_id, step) for step in WORK_STEPS] == [1, 1, 1, 1]
    assert run_cli(["status", "demo"]) == EXIT_OK
    row = capsys.readouterr().out.splitlines()[1].split()
    assert (row[0], row[1], row[2], row[5]) == (
        "call_001",
        "crm_sync",
        "failed",
        "permanent:http_422",
    )
    steps.fix(Step.CRM_SYNC)
    assert run_cli(["reprocess", "demo", "call_001"]) == EXIT_OK

    run_until(
        connect_app, steps.registry(), CONFIG, _state(admin_conn, job.job_id, "done"), what="done"
    )

    assert [steps.count(job.job_id, step) for step in WORK_STEPS] == [1, 1, 1, 2]
    assert [(e["outcome"], e["step"]) for e in job_events(admin_conn, job.job_id)] == [
        ("ok", "transcribe"),
        ("ok", "mask"),
        ("ok", "extract"),
        ("permanent", "crm_sync"),
        ("reprocess", "crm_sync"),
        ("ok", "crm_sync"),
    ]


def test_broken_stt_key_then_reprocess_resumes_at_transcribe(
    admin_conn: Conn,
    connect_app: Callable[[], Conn],
    cli_env: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    jobs = seed_jobs(admin_conn, JOBS)
    steps = FakeSteps()
    steps.fail(Step.TRANSCRIBE, PermanentError("auth"))

    run_until(
        connect_app,
        steps.registry(),
        CONFIG,
        lambda: count_jobs(admin_conn, "failed") == JOBS,
        what="all jobs failed",
    )

    for job in jobs:
        row = job_row(admin_conn, job.job_id)
        assert (row["step"], row["last_error_class"], row["last_error_code"]) == (
            "transcribe",
            "permanent",
            "auth",
        )
    assert steps.count_step(Step.MASK) + steps.count_step(Step.EXTRACT) == 0
    assert steps.count_step(Step.CRM_SYNC) == 0
    steps.fix(Step.TRANSCRIBE)
    capsys.readouterr()
    assert run_cli(["reprocess", "demo", "--all-failed"]) == EXIT_OK
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == JOBS
    assert all(line.endswith("reprocessed step=transcribe") for line in lines)

    run_until(
        connect_app,
        steps.registry(),
        CONFIG,
        lambda: count_jobs(admin_conn, "done") == JOBS,
        what="all jobs done",
    )

    per_step = Counter(step for _, step in steps.calls())
    assert per_step == {
        Step.TRANSCRIBE: 2 * JOBS,
        Step.MASK: JOBS,
        Step.EXTRACT: JOBS,
        Step.CRM_SYNC: JOBS,
    }
    assert all(steps.count(job.job_id, Step.TRANSCRIBE) == TWICE for job in jobs)


def test_reprocess_after_exhausted_retries(
    admin_conn: Conn, connect_app: Callable[[], Conn], cli_env: str
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    steps.fail(Step.CRM_SYNC, TransientError("http_503"), times=EXHAUSTING_FAILURES)

    run_until(
        connect_app,
        steps.registry(),
        CONFIG,
        _state(admin_conn, job.job_id, "failed"),
        what="failed",
    )

    row = job_row(admin_conn, job.job_id)
    assert row["attempts"] == MAX_ATTEMPTS
    assert (row["last_error_class"], row["last_error_code"]) == ("transient", "http_503")
    assert run_cli(["reprocess", "demo", "call_001"]) == EXIT_OK
    assert job_row(admin_conn, job.job_id)["attempts"] == 0

    run_until(
        connect_app, steps.registry(), CONFIG, _state(admin_conn, job.job_id, "done"), what="done"
    )

    assert steps.count(job.job_id, Step.CRM_SYNC) == EXHAUSTING_FAILURES + 1
    for step in (Step.TRANSCRIBE, Step.MASK, Step.EXTRACT):
        assert steps.count(job.job_id, step) == 1, step


def test_reingest_never_reruns_a_done_job(
    admin_conn: Conn, connect_app: Callable[[], Conn], cli_env: str, tmp_path: Path
) -> None:
    write_audio(tmp_path / "recordings" / "call_001.wav")
    manifest = write_manifest(tmp_path / "manifest.json", [manifest_entry("call_001")])
    argv = ["ingest", "--manifest", str(manifest)]
    assert run_cli(argv) == EXIT_OK
    job_id = scalar(admin_conn, "SELECT id FROM jobs")
    steps = FakeSteps()
    run_until(
        connect_app, steps.registry(), CONFIG, _state(admin_conn, job_id, "done"), what="done"
    )
    row_before = job_row(admin_conn, job_id)
    events_before = job_events(admin_conn, job_id)
    calls_before = steps.calls()

    assert run_cli(argv) == EXIT_OK
    deadline = time.monotonic() + IDLE_PASS_S
    run_until(
        connect_app, steps.registry(), CONFIG, lambda: time.monotonic() > deadline, what="1 s pass"
    )

    assert job_row(admin_conn, job_id) == row_before
    assert job_events(admin_conn, job_id) == events_before
    assert steps.calls() == calls_before
