"""Apply a classified failure to a claimed job: schedule the retry or end the job as `failed`.

`voxrelay.queue.errors.decide` makes the (pure) choice; this module performs it through the fenced
writes of `voxrelay.queue.claim`, so a worker that lost its lease changes nothing (`LeaseLost`
propagates unchanged and nothing is logged as if it had worked).

Logs carry ids, the step, the attempt and the error *class and code* only. The stored message is
built from constants by the classifier and is not logged at all; provider text and exception text
never get this far (see `classify`).
"""

from collections.abc import Callable
from typing import Final

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.logging import get_logger
from voxrelay.queue.claim import fail_job, schedule_retry
from voxrelay.queue.errors import GiveUp, Retry, RetryPolicy, decide, default_rand
from voxrelay.queue.model import JobError, Lease

DEFAULT_POLICY: Final = RetryPolicy()

log = get_logger(__name__)


def _log_fields(lease: Lease, error: JobError) -> dict[str, str | int]:
    return {
        "job_id": str(lease.job_id),
        "tenant_id": lease.tenant_id,
        "recording_id": str(lease.recording_id),
        "step": lease.step.value,
        "attempt": lease.attempt,
        "error_class": error.error_class.value,
        "error_code": error.code,
    }


def apply_failure(  # noqa: PLR0913 - policy, jitter source and timing are keyword-only knobs
    conn: Connection[TupleRow],
    lease: Lease,
    error: JobError,
    *,
    policy: RetryPolicy = DEFAULT_POLICY,
    rand: Callable[[], float] = default_rand,
    duration_ms: int | None = None,
) -> Retry | GiveUp:
    """Record `error` for the claimed job and return what was decided.

    `Retry`: the job goes to `retry_wait` until the delay has passed (the attempt is refunded and
    the rate-limit wait counted for `rate_limited`). `GiveUp`: the job ends `failed` at its current
    step with the same class and code (`attempts` shows how many tries it had). Each is one fenced
    transaction that also appends the `job_events` row. `LeaseLost` from either propagates and
    nothing is written or logged. Logs `job.retry_scheduled` or `job.failed`.
    """
    decision = decide(
        error,
        attempt=lease.attempt,
        rate_limited_waits=lease.rate_limited_waits,
        policy=policy,
        rand=rand,
    )
    if isinstance(decision, Retry):
        schedule_retry(
            conn,
            lease,
            error,
            delay_s=decision.delay_s,
            refund_attempt=decision.refund_attempt,
            count_rate_limit_wait=decision.count_rate_limit_wait,
            duration_ms=duration_ms,
        )
        log.warning("job.retry_scheduled", extra=_log_fields(lease, error))
    else:
        fail_job(conn, lease, error, duration_ms=duration_ms)
        log.error("job.failed", extra=_log_fields(lease, error))
    return decision
