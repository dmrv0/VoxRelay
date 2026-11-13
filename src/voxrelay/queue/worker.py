"""The worker: claim one job, run its step, write the result or the classified failure (Task 2.3).

`run_once` is one pass: claim the oldest due job, run exactly one step through the registry while a
`LeaseKeeper` heartbeats, then either advance the job and store the step's output in one fenced
transaction, or record the failure. `run_worker` loops `run_once` until asked to stop.

What happens to a claimed job:
- `attempt > policy.max_attempts` (workers kept dying on it): fails `permanent` /
  `attempts_exhausted` without running the step.
- no handler for its step: fails `permanent` / `no_handler` (visible and reprocessable).
- the step raises: `classify` turns the `Exception` into a `JobError` (only the exception *type*
  is kept, never its text) and `apply_failure` retries or fails the job. `LeaseLost` means another
  worker took the job: only a `lease_lost` event is written. A `BaseException` that is not an
  `Exception` (`KeyboardInterrupt`, `SystemExit`) is never classified: it propagates, the lease
  expires and the job is reclaimed.
- the step returns: the keeper is stopped *first* (a heartbeat queueing behind our own row lock
  would only time out and report a false loss), then `advance` fences and `persist` stores the
  output in the same transaction. A failure of `persist` rolls the advance back and is classified
  like a failure of the step.

Database errors from the queue's own writes are not swallowed: `run_worker` logs `worker.crashed`
with the exception type and re-raises, the process exits non-zero, a running job's lease expires
and another worker takes it. SIGTERM / SIGINT only set an event: the step in progress finishes and
is written, no new job is claimed (the lease is not handed back; if the process is killed instead,
lease expiry covers the job).

Logs carry ids, the step, the attempt, the worker id and error class/code only.
"""

import math
import os
import re
import signal
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from types import FrameType
from typing import Final
from uuid import UUID

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.db.tenancy import tenant_tx
from voxrelay.logging import get_logger
from voxrelay.queue.claim import (
    DEFAULT_LEASE_SECONDS,
    WORKER_ID_RE,
    LeaseLost,
    advance,
    claim_next_job,
    record_lease_lost,
    validate_lease_seconds,
)
from voxrelay.queue.errors import RetryPolicy, classify, default_rand
from voxrelay.queue.heartbeat import DEFAULT_HEARTBEAT_SECONDS, LeaseKeeper
from voxrelay.queue.model import ErrorClass, JobError, Lease, Outcome, Step
from voxrelay.queue.retry import apply_failure
from voxrelay.steps.base import Registry, StepContext, StepResult

DEFAULT_POLL_SECONDS: Final = 1.0

# The length limit of `WORKER_ID_RE` (and of the `locked_by` / `worker_id` columns).
_MAX_WORKER_ID_CHARS: Final = 128
_WORKER_ID_UNSAFE: Final = re.compile(r"[^A-Za-z0-9._:-]")

EXHAUSTED: Final = JobError(
    ErrorClass.PERMANENT, "attempts_exhausted", "attempt limit reached before this run"
)
NO_HANDLER: Final = JobError(ErrorClass.PERMANENT, "no_handler", "no handler for this step")

log = get_logger(__name__)


@dataclass(frozen=True)
class WorkerConfig:
    """Worker identity and timing; `ValueError` unless every value is usable.

    `worker_id` must match `WORKER_ID_RE`, `lease_seconds` is whole seconds in `1..3600`,
    `0 < heartbeat_seconds < lease_seconds` (a beat must land before the lease runs out) and
    `poll_seconds` is a positive, finite pause between claims when the queue is empty.
    """

    worker_id: str
    lease_seconds: int = DEFAULT_LEASE_SECONDS
    heartbeat_seconds: float = DEFAULT_HEARTBEAT_SECONDS
    poll_seconds: float = DEFAULT_POLL_SECONDS
    policy: RetryPolicy = field(default_factory=RetryPolicy)

    def __post_init__(self) -> None:
        if WORKER_ID_RE.match(self.worker_id) is None:
            raise ValueError("invalid worker id")
        validate_lease_seconds(self.lease_seconds)
        if not 0 < self.heartbeat_seconds < self.lease_seconds:
            raise ValueError("heartbeat must be positive and below the lease")
        if not (math.isfinite(self.poll_seconds) and self.poll_seconds > 0):
            raise ValueError("poll interval must be positive and finite")


def default_worker_id() -> str:
    """`<hostname>-<pid>` with characters outside `WORKER_ID_RE` replaced by `-` (at most 128)."""
    suffix = f"-{os.getpid()}"
    host = _WORKER_ID_UNSAFE.sub("-", socket.gethostname())
    return host[: _MAX_WORKER_ID_CHARS - len(suffix)] + suffix


@dataclass(frozen=True)
class RunOutcome:
    """What one pass of `run_once` did: which job and step, and how the attempt ended."""

    job_id: UUID
    tenant_id: str
    step: Step
    outcome: Outcome


@dataclass(frozen=True)
class _Claim:
    """A claimed job with what is needed to finish it (keeps the helpers' signatures short)."""

    conn: Connection[TupleRow]
    lease: Lease
    config: WorkerConfig
    rand: Callable[[], float]

    def fields(self) -> dict[str, str | int]:
        lease = self.lease
        return {
            "job_id": str(lease.job_id),
            "tenant_id": lease.tenant_id,
            "recording_id": str(lease.recording_id),
            "step": lease.step.value,
            "attempt": lease.attempt,
            "worker_id": self.config.worker_id,
        }


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _lost(claim: _Claim, duration_ms: int | None) -> Outcome:
    """Another worker holds the job now: leave a `lease_lost` event, touch nothing else."""
    record_lease_lost(claim.conn, claim.lease, duration_ms=duration_ms)
    log.warning("job.lease_lost", extra=claim.fields())
    return Outcome.LEASE_LOST


def _fail(claim: _Claim, error: JobError, duration_ms: int | None) -> Outcome:
    """Retry or fail the job for `error` (fenced); the outcome is the error's class."""
    try:
        apply_failure(
            claim.conn,
            claim.lease,
            error,
            policy=claim.config.policy,
            rand=claim.rand,
            duration_ms=duration_ms,
        )
    except LeaseLost:
        return _lost(claim, duration_ms)
    return Outcome(error.error_class.value)


def _commit(claim: _Claim, result: StepResult, started: float) -> Outcome:
    """Advance the job and store the output in one fenced transaction (fence first)."""
    duration_ms = _elapsed_ms(started)
    try:
        with tenant_tx(claim.conn, claim.lease.tenant_id) as tx:
            advance(tx, claim.lease, duration_ms=duration_ms)
            result.persist(tx)
    except LeaseLost:
        return _lost(claim, duration_ms)
    except Exception as exc:  # the rollback undid the advance; the job is still ours to fail
        return _fail(claim, classify(exc), duration_ms)
    log.info("job.step_ok", extra={**claim.fields(), "duration_ms": duration_ms})
    return Outcome.OK


def _keeper(claim: _Claim, connect: Callable[[], Connection[TupleRow]]) -> LeaseKeeper:
    config = claim.config
    return LeaseKeeper(
        connect,
        claim.lease,
        lease_seconds=config.lease_seconds,
        interval_s=config.heartbeat_seconds,
    )


def _execute(
    claim: _Claim, connect: Callable[[], Connection[TupleRow]], registry: Registry
) -> Outcome:
    if claim.lease.attempt > claim.config.policy.max_attempts:
        return _fail(claim, EXHAUSTED, None)
    handler = registry.get(claim.lease.step)
    if handler is None:
        return _fail(claim, NO_HANDLER, None)
    keeper = _keeper(claim, connect)
    started = time.monotonic()  # replaced below; this one only covers a keeper that cannot start
    try:
        with keeper:  # stopped again before the fenced write, whatever the handler does
            started = time.monotonic()  # the handler's time starts once the heartbeat runs
            result = handler(StepContext(claim.lease, claim.conn, keeper.check))
    except Exception as exc:  # a BaseException that is not an Exception propagates on purpose
        duration_ms = _elapsed_ms(started)
        # Only the heartbeat's word makes a `LeaseLost` from the handler a loss. One it never saw
        # is classified like any error (transient, so the job is retried); if the lease really was
        # taken, the fenced failure write finds out and records the loss.
        if isinstance(exc, LeaseLost) and keeper.lost:
            return _lost(claim, duration_ms)
        return _fail(claim, classify(exc), duration_ms)
    return _commit(claim, result, started)


def run_once(
    conn: Connection[TupleRow],
    connect: Callable[[], Connection[TupleRow]],
    registry: Registry,
    config: WorkerConfig,
    *,
    rand: Callable[[], float] = default_rand,
) -> RunOutcome | None:
    """Claim and process one job; `None` when nothing is claimable.

    `conn` is the worker's own autocommit connection (no transaction open); `connect` opens the
    extra connection the heartbeat needs. Any step failure is recorded and returned as the outcome;
    only a failure of the queue's own writes, or a `BaseException` that is not an `Exception`,
    escapes.
    """
    lease = claim_next_job(conn, config.worker_id, config.lease_seconds)
    if lease is None:
        return None
    claim = _Claim(conn, lease, config, rand)
    log.info("job.claimed", extra=claim.fields())
    outcome = _execute(claim, connect, registry)
    return RunOutcome(lease.job_id, lease.tenant_id, lease.step, outcome)


def run_worker(
    connect: Callable[[], Connection[TupleRow]],
    registry: Registry,
    config: WorkerConfig,
    stop: threading.Event,
    *,
    rand: Callable[[], float] = default_rand,
) -> int:
    """Process jobs until `stop` is set; return how many were claimed and run to an outcome.

    Opens its own connection. A step in progress finishes before the loop notices `stop`. A
    database error from the queue's own writes, or a connection that cannot be opened at startup,
    is logged as `worker.crashed` (exception type only) and re-raised; the connection (if any) is
    closed and `worker.stopped` logged either way.
    """
    fields = {"worker_id": config.worker_id}
    conn: Connection[TupleRow] | None = None
    processed = 0
    try:
        conn = connect()
        log.info("worker.started", extra=fields)
        while not stop.is_set():
            if run_once(conn, connect, registry, config, rand=rand) is None:
                stop.wait(config.poll_seconds)
            else:
                processed += 1
    except Exception as exc:
        log.error("worker.crashed", extra={**fields, "error_class": type(exc).__name__})
        raise
    finally:
        if conn is not None:
            conn.close()
        log.info("worker.stopped", extra=fields)
    return processed


def install_stop_signals(stop: threading.Event) -> None:
    """Make SIGTERM and SIGINT set `stop` instead of killing the process (main thread only)."""

    def request_stop(signum: int, frame: FrameType | None) -> None:
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
