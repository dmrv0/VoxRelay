"""Task 2.3: the step runner (`run_once`, `run_worker`) with scripted fake steps."""

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import psycopg
import pytest
from psycopg.pq import TransactionStatus

from tests.fakes.steps import FakeSteps
from tests.integration.probes import LogProbe, leaked
from tests.integration.queue_fixtures import (
    count_jobs,
    force_expire,
    job_events,
    job_json,
    job_row,
    logged,
    seconds_from_now,
    seed_jobs,
    take_over,
    wait_until,
)
from tests.integration.sqlutil import Conn
from tests.integration.worker_threads import run_until
from voxrelay.queue.claim import claim_next_job
from voxrelay.queue.errors import (
    AmbiguousError,
    PermanentError,
    RateLimitedError,
    TransientError,
)
from voxrelay.queue.model import Outcome, Step
from voxrelay.queue.worker import RunOutcome, WorkerConfig, run_once, run_worker
from voxrelay.steps.base import StepContext, StepResult

pytestmark = pytest.mark.db

CONFIG = WorkerConfig("w-1", lease_seconds=2, heartbeat_seconds=0.3, poll_seconds=0.05)
SHORT_LEASE = WorkerConfig("w-1", lease_seconds=1, heartbeat_seconds=0.25, poll_seconds=0.05)
EXHAUSTED_ATTEMPTS = 6
SECOND_TRY = 2
MAX_RETURN_S = 2
LIMIT_ATTEMPT = 5
RETRY_AFTER_S = 5
RATE_LIMIT_MIN_DELAY_S = 4.5
PARALLEL_JOBS = 40
PARALLEL_WORKERS = 8
STEPS_PER_JOB = 4
DEADLINE_S = 60
LONG_STEP_S = 2.5
SAME_FIELDS = ("job_id", "tenant_id", "recording_id", "step", "attempt", "worker_id")
POISON_TEXT = "SYNTHETIC-SECRET 0532 000 00 00"
LEAK_NEEDLES = ("SYNTHETIC", "SECRET", "0532 000")
PROBE_EVENT = (
    "INSERT INTO job_events (tenant_id, job_id, step, attempt, outcome, error_class, error_code)"
    " VALUES (%s, %s, 'transcribe', 1, 'transient', 'transient', 'probe')"
)


class Halt(BaseException):
    """Something that is not an `Exception`: a worker must not swallow it."""


def _zero() -> float:
    return 0.0


def _once(
    conn: Conn,
    connect: Callable[[], Conn],
    steps: FakeSteps,
    config: WorkerConfig = CONFIG,
    omit: tuple[Step, ...] = (),
) -> RunOutcome | None:
    return run_once(conn, connect, steps.registry(omit=omit), config, rand=_zero)


def _expected(job_id: Any, step: Step, outcome: Outcome, tenant: str = "demo") -> RunOutcome:
    return RunOutcome(job_id, tenant, step, outcome)


def test_run_once_returns_none_when_idle(app_conn: Conn, connect_app: Callable[[], Conn]) -> None:
    steps = FakeSteps()

    assert _once(app_conn, connect_app, steps) is None
    assert steps.calls() == []


def test_run_once_ok_advances_and_logs(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], log_probe: LogProbe
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()

    outcome = _once(app_conn, connect_app, steps)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.OK)
    row = job_row(admin_conn, job.job_id)
    assert (row["step"], row["state"]) == ("mask", "queued")
    (event,) = job_events(admin_conn, job.job_id)
    assert event["outcome"] == "ok"
    assert event["worker_id"] == "w-1"
    assert event["duration_ms"] >= 0
    for name in ("job.claimed", "job.step_ok"):
        (entry,) = logged(log_probe, name)
        assert all(field in entry for field in SAME_FIELDS), entry
        assert entry["job_id"] == str(job.job_id)
        assert entry["recording_id"] == str(job.recording_id)
        assert (entry["tenant_id"], entry["step"], entry["attempt"]) == ("demo", "transcribe", 1)
        assert entry["worker_id"] == "w-1"


def test_step_context_carries_the_lease_the_connection_and_a_working_check(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    seen: list[StepContext] = []

    def hook(ctx: StepContext) -> None:
        ctx.check_lease()
        seen.append(ctx)

    steps.on_call(Step.TRANSCRIBE, hook)

    _once(app_conn, connect_app, steps)

    (ctx,) = seen
    assert (ctx.lease.job_id, ctx.lease.step, ctx.lease.worker_id) == (
        job.job_id,
        Step.TRANSCRIBE,
        "w-1",
    )
    assert ctx.conn is app_conn


def test_run_worker_walks_all_steps_to_done(
    admin_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()

    processed = run_until(
        connect_app,
        steps.registry(),
        CONFIG,
        lambda: job_row(admin_conn, job.job_id)["state"] == "done",
        what="the job to be done",
        timeout_s=10,
    )

    assert processed == STEPS_PER_JOB
    assert [step for _, step in steps.calls()] == [
        Step.TRANSCRIBE,
        Step.MASK,
        Step.EXTRACT,
        Step.CRM_SYNC,
    ]
    assert [(e["step"], e["outcome"]) for e in job_events(admin_conn, job.job_id)] == [
        ("transcribe", "ok"),
        ("mask", "ok"),
        ("extract", "ok"),
        ("crm_sync", "ok"),
    ]


def test_run_worker_logs_start_and_stop_and_closes_its_connection(
    connect_app: Callable[[], Conn], log_probe: LogProbe
) -> None:
    opened: list[Conn] = []

    def tracked() -> Conn:
        conn = connect_app()
        opened.append(conn)
        return conn

    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run_worker, tracked, FakeSteps().registry(), CONFIG, stop, rand=_zero)
        try:
            wait_until(
                lambda: bool(log_probe.by_event("worker.started")),
                timeout_s=10,
                what="worker.started",
            )
        finally:
            stop.set()
        processed = future.result(timeout=10)

    assert processed == 0
    assert [entry["worker_id"] for entry in logged(log_probe, "worker.started")] == ["w-1"]
    assert [entry["worker_id"] for entry in logged(log_probe, "worker.stopped")] == ["w-1"]
    assert [conn.closed for conn in opened] == [True]


def test_run_worker_logs_a_crash_and_reraises(
    admin_conn: Conn, connect_app: Callable[[], Conn], log_probe: LogProbe
) -> None:
    pids: list[int] = []

    def tracked() -> Conn:
        conn = connect_app()
        pids.append(conn.info.backend_pid)
        return conn

    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run_worker, tracked, FakeSteps().registry(), CONFIG, stop, rand=_zero)
        try:
            wait_until(
                lambda: bool(pids) and bool(log_probe.by_event("worker.started")),
                timeout_s=10,
                what="the worker to start",
            )
            admin_conn.execute("SELECT pg_terminate_backend(%s)", (pids[0],))
            with pytest.raises(psycopg.OperationalError) as excinfo:
                future.result(timeout=10)
        finally:
            stop.set()

    crashed = logged(log_probe, "worker.crashed")
    assert [entry["error_class"] for entry in crashed] == [type(excinfo.value).__name__]
    assert len(logged(log_probe, "worker.stopped")) == 1
    assert leaked(log_probe.dump(), ["terminating connection", "administrator"]) == []


def test_transient_failure_schedules_retry(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    steps.fail(Step.TRANSCRIBE, TransientError("http_500"), times=1)

    first = _once(app_conn, connect_app, steps)

    assert first == _expected(job.job_id, Step.TRANSCRIBE, Outcome.TRANSIENT)
    row = job_row(admin_conn, job.job_id)
    assert (row["state"], row["attempts"]) == ("retry_wait", 1)
    second = _once(app_conn, connect_app, steps)
    assert second == _expected(job.job_id, Step.TRANSCRIBE, Outcome.OK)
    assert steps.count(job.job_id, Step.TRANSCRIBE) == SECOND_TRY
    assert [e["outcome"] for e in job_events(admin_conn, job.job_id)] == ["transient", "ok"]
    assert job_events(admin_conn, job.job_id)[1]["attempt"] == SECOND_TRY


def test_ambiguous_failure_schedules_retry_consuming_an_attempt(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    steps.fail(Step.TRANSCRIBE, AmbiguousError("read_timeout"), times=1)

    outcome = _once(app_conn, connect_app, steps)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.AMBIGUOUS)
    row = job_row(admin_conn, job.job_id)
    assert (row["state"], row["attempts"], row["last_error_class"]) == (
        "retry_wait",
        1,
        "ambiguous",
    )


def test_rate_limited_failure_refunds_attempt(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    steps.fail(Step.TRANSCRIBE, RateLimitedError("http_429", retry_after_s=RETRY_AFTER_S), times=1)

    outcome = _once(app_conn, connect_app, steps)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.RATE_LIMITED)
    row = job_row(admin_conn, job.job_id)
    assert (row["state"], row["attempts"], row["rate_limited_waits"]) == ("retry_wait", 0, 1)
    assert seconds_from_now(admin_conn, job.job_id, "next_run_at") >= RATE_LIMIT_MIN_DELAY_S
    assert _once(app_conn, connect_app, steps) is None


def test_permanent_failure_fails_job(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    steps.fail(Step.TRANSCRIBE, PermanentError("audio_truncated"))

    outcome = _once(app_conn, connect_app, steps)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.PERMANENT)
    row = job_row(admin_conn, job.job_id)
    assert row["state"] == "failed"
    assert (row["last_error_class"], row["last_error_code"]) == ("permanent", "audio_truncated")
    assert _once(app_conn, connect_app, steps) is None


def test_unexpected_exception_is_sanitized(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], log_probe: LogProbe
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    steps.fail(Step.TRANSCRIBE, RuntimeError(POISON_TEXT), times=1)

    outcome = _once(app_conn, connect_app, steps)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.TRANSIENT)
    row = job_row(admin_conn, job.job_id)
    assert (row["last_error_class"], row["last_error_code"]) == ("transient", "unexpected_error")
    assert row["last_error_message"] == "RuntimeError"
    stored = job_json(admin_conn, job.job_id)
    assert leaked(stored, LEAK_NEEDLES) == []
    assert leaked(log_probe.dump(), LEAK_NEEDLES) == []


def test_missing_handler_fails_visibly(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1, step="mask")[0]
    steps = FakeSteps()

    outcome = _once(app_conn, connect_app, steps, omit=(Step.MASK,))

    assert outcome == _expected(job.job_id, Step.MASK, Outcome.PERMANENT)
    row = job_row(admin_conn, job.job_id)
    assert (row["state"], row["step"]) == ("failed", "mask")
    assert (row["last_error_class"], row["last_error_code"]) == ("permanent", "no_handler")
    assert steps.calls() == []


def test_attempts_exhausted_at_claim(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    admin_conn.execute("UPDATE jobs SET attempts = %s", (EXHAUSTED_ATTEMPTS,))
    steps = FakeSteps()

    outcome = _once(app_conn, connect_app, steps)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.PERMANENT)
    row = job_row(admin_conn, job.job_id)
    assert row["state"] == "failed"
    assert (row["last_error_class"], row["last_error_code"]) == ("permanent", "attempts_exhausted")
    assert steps.calls() == []


def test_attempt_at_the_limit_still_runs(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    admin_conn.execute("UPDATE jobs SET attempts = %s", (LIMIT_ATTEMPT,))
    steps = FakeSteps()

    outcome = _once(app_conn, connect_app, steps)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.OK)
    assert steps.count(job.job_id, Step.TRANSCRIBE) == 1


def test_persist_runs_after_fence_in_same_transaction(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    inside: list[Any] = []

    def persist(tx: Conn) -> None:
        inside.append(tx.info.transaction_status)
        inside.append(
            tx.execute("SELECT step, state FROM jobs WHERE id = %s", (job.job_id,)).fetchone()
        )

    steps.on_call(Step.TRANSCRIBE, lambda ctx: StepResult(persist=persist))

    _once(app_conn, connect_app, steps)

    assert inside == [TransactionStatus.INTRANS, ("mask", "queued")]
    assert job_row(admin_conn, job.job_id)["step"] == "mask"


def test_persist_failure_rolls_back_advance(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()

    def persist(tx: Conn) -> None:
        raise TransientError("http_503")

    steps.on_call(Step.TRANSCRIBE, lambda ctx: StepResult(persist=persist))

    outcome = _once(app_conn, connect_app, steps)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.TRANSIENT)
    row = job_row(admin_conn, job.job_id)
    assert (row["step"], row["state"], row["attempts"]) == ("transcribe", "retry_wait", 1)
    assert row["last_error_code"] == "http_503"
    assert [e["outcome"] for e in job_events(admin_conn, job.job_id)] == ["transient"]


def test_lease_lost_during_step_discards_result(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], log_probe: LogProbe
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    thief = connect_app()
    steps = FakeSteps()

    def probe(tx: Conn) -> None:
        tx.execute(PROBE_EVENT, ("demo", job.job_id))

    def steal_then_return(ctx: StepContext) -> StepResult:
        take_over(admin_conn, thief, ctx.lease.job_id, "w-other")
        return StepResult(persist=probe)

    steps.on_call(Step.TRANSCRIBE, steal_then_return)

    outcome = _once(app_conn, connect_app, steps)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.LEASE_LOST)
    row = job_row(admin_conn, job.job_id)
    assert (row["locked_by"], row["step"], row["state"]) == ("w-other", "transcribe", "running")
    events = job_events(admin_conn, job.job_id)
    assert "probe" not in [e["error_code"] for e in events]
    assert {e["error_code"] for e in events} == {"lease_expired", "lease_lost"}
    assert {e["worker_id"] for e in events} == {"w-1"}
    assert all(e["outcome"] == "lease_lost" for e in events)
    assert logged(log_probe, "job.lease_lost")


def test_handler_can_abort_on_lost_lease(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()

    def spin(ctx: StepContext) -> None:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            ctx.check_lease()
            time.sleep(0.05)
        raise AssertionError("the lease loss was never reported")

    steps.on_call(Step.TRANSCRIBE, spin)
    worker_conn = connect_app()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_once, worker_conn, connect_app, steps)
        wait_until(
            lambda: job_row(admin_conn, job.job_id)["state"] == "running",
            timeout_s=10,
            what="the step to start",
        )
        take_over(admin_conn, app_conn, job.job_id, "w-other")
        started = time.monotonic()
        outcome = future.result(timeout=10)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.LEASE_LOST)
    assert time.monotonic() - started < MAX_RETURN_S
    assert job_row(admin_conn, job.job_id)["locked_by"] == "w-other"


def test_heartbeat_runs_during_the_step(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps(sleep={Step.TRANSCRIBE: LONG_STEP_S})
    stop = threading.Event()

    def thief() -> list[Any]:
        conn = connect_app()
        taken = []
        while not stop.is_set():
            got = claim_next_job(conn, "w-thief", 1)
            # Once the step commits, the next step is due and fair game; only a steal of the
            # step under test would mean the heartbeat failed.
            if got is not None and got.step is Step.TRANSCRIBE:
                taken.append(got)
            time.sleep(0.1)
        return taken

    with ThreadPoolExecutor(max_workers=2) as pool:
        # The thief starts only once the worker holds the job; a queued job is fair game.
        step_future = pool.submit(_once, connect_app(), connect_app, steps, SHORT_LEASE)
        wait_until(
            lambda: job_row(admin_conn, job.job_id)["state"] == "running",
            timeout_s=10,
            what="the step to start",
        )
        thief_future = pool.submit(thief)
        outcome = step_future.result(timeout=15)
        stop.set()
        taken = thief_future.result(timeout=10)

    assert outcome == _expected(job.job_id, Step.TRANSCRIBE, Outcome.OK)
    assert taken == []


def test_parallel_workers_process_each_step_once(
    admin_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_jobs(admin_conn, PARALLEL_JOBS, tenants=("demo", "acme"))
    steps = FakeSteps()

    processed = run_until(
        connect_app,
        steps.registry(),
        CONFIG,
        lambda: count_jobs(admin_conn, "done") == PARALLEL_JOBS,
        what="all jobs done",
        workers=PARALLEL_WORKERS,
        timeout_s=DEADLINE_S,
    )

    counts = steps.counts()
    assert len(counts) == PARALLEL_JOBS * STEPS_PER_JOB
    assert set(counts.values()) == {1}
    assert processed == PARALLEL_JOBS * STEPS_PER_JOB


def test_base_exception_propagates(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1)[0]
    steps = FakeSteps()
    steps.fail(Step.TRANSCRIBE, Halt())
    threads_before = threading.active_count()

    with pytest.raises(Halt):
        _once(app_conn, connect_app, steps)

    row = job_row(admin_conn, job.job_id)
    assert (row["state"], row["locked_by"], row["step"]) == ("running", "w-1", "transcribe")
    assert job_events(admin_conn, job.job_id) == []
    assert threading.active_count() == threads_before  # the heartbeat thread was stopped
    force_expire(admin_conn, job.job_id)
    assert claim_next_job(app_conn, "w-2", 2) is not None  # the job is reclaimable
