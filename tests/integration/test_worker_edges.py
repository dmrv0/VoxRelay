"""Task 2.3 (builder's additions): runner edges the acceptance tests leave open.

A step that fails after losing its lease, a `persist` that raises plain exceptions, the real
`cli worker` command (a job that cannot run fails visibly and the worker stops on SIGTERM),
reprocess details (repeated ids, log events) and the message of `JobsError`.
"""

import os
import signal
import threading
from collections.abc import Callable, Iterator
from typing import Any
from uuid import UUID

import psycopg
import pytest
from psycopg.pq import TransactionStatus

from tests.fakes.steps import FakeSteps
from tests.integration.probes import LogProbe, leaked
from tests.integration.queue_fixtures import (
    job_events,
    job_json,
    job_row,
    logged,
    seed_jobs,
    take_over,
    wait_until,
)
from tests.integration.sqlutil import Conn, insert_recording
from tests.integration.status_fixture import seed_status_fixture
from tests.integration.transcribe_fixtures import TEST_KEY_B64
from voxrelay.cli import main
from voxrelay.queue.claim import LeaseLost
from voxrelay.queue.errors import TransientError
from voxrelay.queue.jobs import JobsError, job_status, reprocess
from voxrelay.queue.model import Outcome, Step
from voxrelay.queue.worker import WorkerConfig, run_once, run_worker
from voxrelay.steps.base import StepContext, StepResult

pytestmark = pytest.mark.db

CONFIG = WorkerConfig("w-1", lease_seconds=2, heartbeat_seconds=0.3, poll_seconds=0.05)
POISON = "SYNTHETIC-SECRET 0532 000 00 00"
NEEDLES = ("SYNTHETIC", "SECRET", "0532 000")
WAIT_S = 15.0


def _zero() -> float:
    return 0.0


@pytest.fixture
def signals_restored() -> Iterator[None]:
    """Handlers are put back afterwards; a stray SIGTERM is ignored instead of ending the run."""
    term, interrupt = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    yield
    signal.signal(signal.SIGTERM, term)
    signal.signal(signal.SIGINT, interrupt)


def test_step_failing_after_the_lease_was_lost_records_only_the_loss(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    thief = connect_app()
    steps = FakeSteps()

    def steal_then_fail(ctx: StepContext) -> StepResult:
        take_over(admin_conn, thief, ctx.lease.job_id, "w-other")
        raise TransientError("http_503")

    steps.on_call(Step.TRANSCRIBE, steal_then_fail)

    outcome = run_once(app_conn, connect_app, steps.registry(), CONFIG, rand=_zero)

    assert outcome is not None
    assert outcome.outcome is Outcome.LEASE_LOST
    row = job_row(admin_conn, job.job_id)
    assert (row["locked_by"], row["state"], row["attempts"]) == ("w-other", "running", 2)
    events = job_events(admin_conn, job.job_id)
    assert {e["outcome"] for e in events} == {"lease_lost"}
    assert "http_503" not in {e["error_code"] for e in events}


def test_persist_raising_a_plain_exception_is_sanitized_and_retried(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], log_probe: LogProbe
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()

    def persist(tx: Conn) -> None:
        raise RuntimeError(POISON)

    steps.on_call(Step.TRANSCRIBE, lambda ctx: StepResult(persist=persist))

    outcome = run_once(app_conn, connect_app, steps.registry(), CONFIG, rand=_zero)

    assert outcome is not None
    assert outcome.outcome is Outcome.TRANSIENT
    row = job_row(admin_conn, job.job_id)
    assert (row["step"], row["state"], row["last_error_code"]) == (
        "transcribe",
        "retry_wait",
        "unexpected_error",
    )
    assert row["last_error_message"] == "RuntimeError"
    assert leaked(job_json(admin_conn, job.job_id), NEEDLES) == []
    assert leaked(log_probe.dump(), NEEDLES) == []


def test_cli_worker_fails_a_job_without_an_extraction_visibly_and_stops_on_sigterm(  # noqa: PLR0913, PLR0917 - fixtures
    admin_conn: Conn,
    connect_admin: Callable[[], Conn],
    cli_env: str,
    log_probe: LogProbe,
    signals_restored: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STT_PROVIDER", "fake")
    monkeypatch.setenv("TRANSCRIPT_KEY", TEST_KEY_B64)
    job = seed_jobs(admin_conn, 1, step="crm_sync")[0]  # no extraction row: crm_sync cannot run
    watcher_conn = connect_admin()
    seen: list[str] = []

    def stop_once_failed() -> None:
        try:
            wait_until(
                lambda: job_row(watcher_conn, job.job_id)["state"] == "failed",
                timeout_s=WAIT_S,
                what="the job to fail",
            )
        except AssertionError as exc:
            seen.append(str(exc))
        finally:
            os.kill(os.getpid(), signal.SIGTERM)

    watcher = threading.Thread(target=stop_once_failed)
    watcher.start()
    try:
        code = main(["worker", "--worker-id", "w-cli", "--poll-seconds", "0.05"])
    finally:
        watcher.join(timeout=WAIT_S)

    assert (code, seen) == (0, [])
    row = job_row(admin_conn, job.job_id)
    assert (row["state"], row["step"], row["locked_by"]) == ("failed", "crm_sync", None)
    assert (row["last_error_class"], row["last_error_code"]) == ("permanent", "extraction_missing")
    assert [e["worker_id"] for e in logged(log_probe, "worker.stopped")] == ["w-cli"]


def test_a_repeated_id_is_reported_once_and_reset_once(
    admin_conn: Conn, app_conn: Conn, log_probe: LogProbe
) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)

    results = reprocess(app_conn, "demo", ["call_003", "call_003", "call_999", "call_999"])

    assert [(r.external_id, r.reprocessed) for r in results] == [
        ("call_003", True),
        ("call_999", False),
    ]
    assert [e["outcome"] for e in job_events(admin_conn, ids["call_003"])] == ["reprocess"]
    (entry,) = logged(log_probe, "job.reprocessed")
    assert entry["job_id"] == str(ids["call_003"])
    assert (entry["tenant_id"], entry["step"]) == ("demo", "crm_sync")
    assert UUID(entry["recording_id"])


def test_reprocess_with_no_ids_changes_nothing(admin_conn: Conn, app_conn: Conn) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)

    assert reprocess(app_conn, "demo", []) == []
    assert job_row(admin_conn, ids["call_003"])["state"] == "failed"


def test_rejected_reprocess_logs_no_reprocessed_event(
    admin_conn: Conn, app_conn: Conn, log_probe: LogProbe
) -> None:
    seed_status_fixture(admin_conn, parked=True)

    reprocess(app_conn, "demo", ["call_004", "call_006"])

    assert logged(log_probe, "job.reprocessed") == []


def test_jobs_error_message_is_the_code_only(app_conn: Conn) -> None:
    with pytest.raises(JobsError) as invalid:
        job_status(app_conn, "NOT A TENANT")
    with pytest.raises(JobsError) as unknown:
        job_status(app_conn, "ghost")

    assert str(invalid.value) == "invalid_tenant"
    assert str(unknown.value) == "unknown_tenant"


def test_status_leaves_the_connection_idle_after_a_rejected_tenant(app_conn: Conn) -> None:
    with pytest.raises(JobsError):
        job_status(app_conn, "ghost")

    assert job_status(app_conn, "demo") == []


def test_step_context_tx_is_scoped_to_the_leases_tenant(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    insert_recording(admin_conn, "acme", "call_acme")
    steps = FakeSteps()
    seen: dict[str, Any] = {}

    def read(ctx: StepContext) -> None:
        with ctx.tx() as tx:
            seen["tenant"] = tx.execute("SELECT current_setting('app.tenant_id')").fetchone()
            seen["visible"] = tx.execute(
                "SELECT external_id FROM recordings ORDER BY external_id"
            ).fetchall()
            seen["acme"] = tx.execute(
                "SELECT count(*) FROM recordings WHERE tenant_id = 'acme'"
            ).fetchone()
            seen["inside"] = tx.info.transaction_status
        seen["after"] = ctx.conn.info.transaction_status

    steps.on_call(Step.TRANSCRIBE, read)

    outcome = run_once(app_conn, connect_app, steps.registry(), CONFIG, rand=_zero)

    assert outcome is not None
    assert outcome.outcome is Outcome.OK
    assert seen == {
        "tenant": ("demo",),
        "visible": [(job.external_id,)],
        "acme": (0,),
        "inside": TransactionStatus.INTRANS,
        "after": TransactionStatus.IDLE,
    }


def test_lease_lost_raised_by_a_step_the_heartbeat_never_saw_is_classified_like_any_error(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    steps.fail(Step.TRANSCRIBE, LeaseLost(job.job_id), times=1)

    outcome = run_once(app_conn, connect_app, steps.registry(), CONFIG, rand=_zero)

    assert outcome is not None
    assert outcome.outcome is Outcome.TRANSIENT  # the lease is still ours: the job is retried
    row = job_row(admin_conn, job.job_id)
    assert (row["state"], row["attempts"], row["last_error_code"]) == (
        "retry_wait",
        1,
        "unexpected_error",
    )
    assert row["last_error_message"] == "LeaseLost"
    assert [e["outcome"] for e in job_events(admin_conn, job.job_id)] == ["transient"]


def test_lease_lost_raised_by_a_step_after_a_real_takeover_is_still_a_loss(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    thief = connect_app()
    steps = FakeSteps()

    def steal_then_raise(ctx: StepContext) -> StepResult:
        take_over(admin_conn, thief, ctx.lease.job_id, "w-other")
        raise LeaseLost(ctx.lease.job_id)

    steps.on_call(Step.TRANSCRIBE, steal_then_raise)

    outcome = run_once(app_conn, connect_app, steps.registry(), CONFIG, rand=_zero)

    assert outcome is not None
    assert outcome.outcome is Outcome.LEASE_LOST  # the fenced failure write is the authority
    row = job_row(admin_conn, job.job_id)
    assert (row["locked_by"], row["state"]) == ("w-other", "running")
    assert {e["outcome"] for e in job_events(admin_conn, job.job_id)} == {"lease_lost"}


def test_run_worker_logs_a_startup_connection_failure(log_probe: LogProbe) -> None:
    def refuse() -> Conn:
        raise psycopg.OperationalError(POISON)

    with pytest.raises(psycopg.OperationalError):
        run_worker(refuse, FakeSteps().registry(), CONFIG, threading.Event(), rand=_zero)

    assert [e["error_class"] for e in logged(log_probe, "worker.crashed")] == ["OperationalError"]
    assert [e["worker_id"] for e in logged(log_probe, "worker.stopped")] == ["w-1"]
    assert logged(log_probe, "worker.started") == []
    assert leaked(log_probe.dump(), NEEDLES) == []
