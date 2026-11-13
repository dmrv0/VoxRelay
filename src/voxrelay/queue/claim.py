"""Claiming jobs, and the fenced writes that move or end a claimed job.

Design (docs/tasks/21-queue-claim.md):
- `claim_next_job` calls the SECURITY DEFINER function of the same name: the tenant of a job is not
  known until it is claimed, so the claim cannot run under a tenant context. The function takes
  the oldest due row with `FOR UPDATE SKIP LOCKED` (so concurrent claimers never wait for, or get,
  the same row), hands out a fresh random lease token and counts the attempt.
- A lease is `lease_token` + `lease_until`. A job whose lease expired is claimed again by whoever
  asks next; the token changes, so the previous owner is fenced out.
- Every write that completes, retries, fails or extends a lease is a single `UPDATE jobs ...
  WHERE id = ... AND lease_token = ... AND state = 'running'` (the *fence*). Zero rows means the
  lease was lost: `LeaseLost` is raised and the surrounding transaction rolls back, so nothing a
  stale worker computed is stored. The fence is the token, not the clock: a lease whose
  `lease_until` passed is still valid until somebody actually takes the job over.
- `advance` runs inside the caller's tenant transaction and fences *first*: the UPDATE takes the
  row lock (claimers skip the row) and a stale worker aborts before it writes any step output.
- A heartbeat waits at most two seconds for the row lock (`lock_timeout`): the worker's own fenced
  `advance` holds it while it commits, and a keeper must report that, not hang behind it.
- `require_lease` is the same fence for a write a step makes before it finishes (the CRM outcome
  rows of Task 6.2): it locks the job row and raises `LeaseLost` for anyone but the owner.
- The delay of a retry is passed as a duration and added to the database's clock: Python never
  writes absolute run times (one clock decides: Postgres).
- Errors and logs carry ids and fixed text only: never a lease token, a step's output or a
  provider's error text.
"""

import math
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Final
from uuid import UUID

from psycopg import Connection
from psycopg.pq import TransactionStatus
from psycopg.rows import TupleRow

from voxrelay.db.tenancy import TenantContextError, require_open_tx, tenant_tx
from voxrelay.queue.model import MAX_DELAY_S, JobError, JobState, Lease, Outcome, Step, next_step

# The public API. `MAX_DELAY_S` is defined in `voxrelay.queue.model` (the pure retry policy enforces
# it too) and re-exported here, because callers and tests have always imported it from this module.
__all__ = [
    "DEFAULT_LEASE_SECONDS",
    "LEASE_LOST_CODE",
    "MAX_DELAY_S",
    "MAX_LEASE_SECONDS",
    "WORKER_ID_RE",
    "LeaseLost",
    "advance",
    "claim_next_job",
    "fail_job",
    "heartbeat",
    "record_lease_lost",
    "require_lease",
    "schedule_retry",
    "validate_lease_seconds",
]

DEFAULT_LEASE_SECONDS: Final = 30
MAX_LEASE_SECONDS: Final = 3600
# `\Z`, not `$`: Python's `$` also matches before a trailing newline.
WORKER_ID_RE: Final = re.compile(r"^[A-Za-z0-9._:-]{1,128}\Z")

LEASE_LOST_CODE: Final = "lease_lost"

# A heartbeat gives up on a row lock after this long instead of queueing behind the worker's own
# fenced transaction (which holds the row lock while it commits the step's output).
_HEARTBEAT_LOCK_TIMEOUT: Final = "SET LOCAL lock_timeout = '2s'"

_CLAIM: Final = """
SELECT job_id, tenant_id, recording_id, step, attempt, rate_limited_waits, lease_token,
       lease_until
FROM public.claim_next_job(%s, %s)
"""

# Every fenced statement ends with the same WHERE: the job, its tenant, the lease token, and
# `state = 'running'` (a job that left `running` has no valid lease, whatever the token says).
_HEARTBEAT: Final = """
UPDATE jobs SET lease_until = now() + make_interval(secs => %(seconds)s::double precision),
                updated_at = now()
WHERE id = %(job)s AND tenant_id = %(tenant)s AND lease_token = %(token)s AND state = 'running'
RETURNING lease_until
"""
_REQUIRE_LEASE: Final = """
SELECT 1 FROM jobs
WHERE id = %(job)s AND tenant_id = %(tenant)s AND lease_token = %(token)s AND state = 'running'
  AND step = %(step)s::job_step
FOR UPDATE
"""
_ADVANCE: Final = """
UPDATE jobs SET step = %(new_step)s::job_step, state = %(state)s::job_state, attempts = 0,
                rate_limited_waits = 0, next_run_at = now(), last_error_class = NULL,
                last_error_code = NULL, last_error_message = NULL, lease_token = NULL,
                lease_until = NULL, locked_by = NULL, updated_at = now()
WHERE id = %(job)s AND tenant_id = %(tenant)s AND lease_token = %(token)s AND state = 'running'
  AND step = %(step)s::job_step
RETURNING id
"""
_RETRY: Final = """
UPDATE jobs SET state = 'retry_wait',
                next_run_at = now() + make_interval(secs => %(delay)s::double precision),
                attempts = attempts - %(refund)s,
                rate_limited_waits = rate_limited_waits + %(wait)s,
                last_error_class = %(error_class)s::job_error_class, last_error_code = %(code)s,
                last_error_message = %(message)s, lease_token = NULL, lease_until = NULL,
                locked_by = NULL, updated_at = now()
WHERE id = %(job)s AND tenant_id = %(tenant)s AND lease_token = %(token)s AND state = 'running'
RETURNING id
"""
_FAIL: Final = """
UPDATE jobs SET state = 'failed', last_error_class = %(error_class)s::job_error_class,
                last_error_code = %(code)s, last_error_message = %(message)s,
                lease_token = NULL, lease_until = NULL, locked_by = NULL, updated_at = now()
WHERE id = %(job)s AND tenant_id = %(tenant)s AND lease_token = %(token)s AND state = 'running'
RETURNING id
"""
_INSERT_EVENT: Final = """
INSERT INTO job_events (tenant_id, job_id, step, attempt, outcome, error_class, error_code,
                        message, duration_ms, worker_id)
VALUES (%(tenant)s, %(job)s, %(step)s::job_step, %(attempt)s, %(outcome)s::job_outcome,
        %(error_class)s::job_error_class, %(code)s, %(message)s, %(duration_ms)s, %(worker)s)
"""

_NO_ERROR: Final[Mapping[str, Any]] = {"error_class": None, "code": None, "message": None}


class LeaseLost(Exception):
    """The caller no longer owns the job (another worker holds a newer lease, or it finished).

    The message is fixed; `job_id` says which job. Never carries the token.
    """

    def __init__(self, job_id: UUID) -> None:
        super().__init__("lease lost")
        self.job_id = job_id


def _check_worker_id(worker_id: str) -> None:
    if not isinstance(worker_id, str) or WORKER_ID_RE.match(worker_id) is None:
        raise ValueError("invalid worker id")


def validate_lease_seconds(lease_seconds: int) -> None:
    """Raise `ValueError` unless `lease_seconds` is whole seconds in `1..MAX_LEASE_SECONDS`.

    `bool` is an int in Python but not a duration, so it is refused. Shared by the claim, the
    heartbeat and `LeaseKeeper`, so one rule decides what a usable lease length is.
    """
    if (
        isinstance(lease_seconds, bool)
        or not isinstance(lease_seconds, int)
        or not 1 <= lease_seconds <= MAX_LEASE_SECONDS
    ):
        raise ValueError("invalid lease seconds")


def _check_delay(delay_s: float) -> None:
    if not (math.isfinite(delay_s) and 0 <= delay_s <= MAX_DELAY_S):
        raise ValueError("invalid retry delay")


def claim_next_job(
    conn: Connection[TupleRow], worker_id: str, lease_seconds: int = DEFAULT_LEASE_SECONDS
) -> Lease | None:
    """Claim the oldest due job for `worker_id`, or return `None` if nothing is due.

    Needs no tenant context (the definer function crosses tenants) but does need a connection
    with no open transaction, so the claim commits by itself. Raises `ValueError` for a worker id
    outside `WORKER_ID_RE` or a lease outside `1..MAX_LEASE_SECONDS` seconds (before any SQL), and
    `TenantContextError` if a transaction is open.
    """
    _check_worker_id(worker_id)
    validate_lease_seconds(lease_seconds)
    if conn.info.transaction_status is not TransactionStatus.IDLE:
        raise TenantContextError("claim_next_job needs a connection with no open transaction")
    row = conn.execute(_CLAIM, (worker_id, lease_seconds)).fetchone()
    if row is None:
        return None
    return Lease(
        job_id=row[0],
        tenant_id=row[1],
        recording_id=row[2],
        step=Step(row[3]),
        attempt=row[4],
        rate_limited_waits=row[5],
        token=row[6],
        until=row[7],
        worker_id=worker_id,
    )


def _fence(tx: Connection[TupleRow], statement: str, lease: Lease, **params: Any) -> TupleRow:
    """Run a fenced `UPDATE ... RETURNING`; no row means this lease no longer owns the job."""
    bind = {"job": lease.job_id, "tenant": lease.tenant_id, "token": lease.token, **params}
    row = tx.execute(statement, bind).fetchone()
    if row is None:
        raise LeaseLost(lease.job_id)
    return row


def _error_fields(error: JobError) -> dict[str, Any]:
    """The columns a failure fills; an empty message is stored as NULL."""
    return {
        "error_class": error.error_class,
        "code": error.code,
        "message": error.message or None,
    }


def _insert_event(
    tx: Connection[TupleRow],
    lease: Lease,
    outcome: Outcome,
    error: Mapping[str, Any],
    duration_ms: int | None,
) -> None:
    tx.execute(
        _INSERT_EVENT,
        {
            **error,
            "tenant": lease.tenant_id,
            "job": lease.job_id,
            "step": lease.step,
            "attempt": lease.attempt,
            "outcome": outcome,
            "duration_ms": duration_ms,
            "worker": lease.worker_id,
        },
    )


def heartbeat(
    conn: Connection[TupleRow], lease: Lease, lease_seconds: int = DEFAULT_LEASE_SECONDS
) -> datetime:
    """Extend the lease to `now + lease_seconds` and return the new `lease_until`.

    Runs in its own tenant transaction. Raises `LeaseLost` if the job was taken over or ended, and
    `psycopg.errors.LockNotAvailable` if the row stays locked by another transaction for more than
    two seconds (the caller treats that like any other failed heartbeat and tries again).
    """
    validate_lease_seconds(lease_seconds)
    with tenant_tx(conn, lease.tenant_id) as tx:
        tx.execute(_HEARTBEAT_LOCK_TIMEOUT)
        row = _fence(tx, _HEARTBEAT, lease, seconds=lease_seconds)
    until: datetime = row[0]
    return until


def require_lease(tx: Connection[TupleRow], lease: Lease) -> None:
    """Fence a write a step makes before it finishes (the CRM outcome rows of Task 6.2).

    Locks the job row (`SELECT ... FOR UPDATE`) in the caller's open tenant transaction and checks
    the lease token, `running` and the step: a takeover cannot slip in before the transaction ends,
    and a stale worker aborts before it writes anything. Raises `LeaseLost` (the caller's
    transaction rolls back) and `TenantContextError` outside an open transaction.
    """
    require_open_tx(tx)
    _fence(tx, _REQUIRE_LEASE, lease, step=lease.step)


def advance(tx: Connection[TupleRow], lease: Lease, *, duration_ms: int) -> Step:
    """Move the job to the step after `lease.step` and return it (`Step.DONE` ends the job).

    Must run inside the caller's open tenant transaction, next to the step's output writes
    (`TenantContextError` otherwise): fence first, so a stale worker aborts before writing output,
    and one commit stores the output, the new step and the `ok` event together. Counters
    (`attempts`, `rate_limited_waits`) restart for the new step and the last error is cleared (its
    history stays in `job_events`). Raises `LeaseLost` (the caller's transaction must roll back).
    """
    require_open_tx(tx)
    new_step = next_step(lease.step)
    state = JobState.DONE if new_step is Step.DONE else JobState.QUEUED
    _fence(tx, _ADVANCE, lease, step=lease.step, new_step=new_step, state=state)
    _insert_event(tx, lease, Outcome.OK, _NO_ERROR, duration_ms)
    return new_step


def schedule_retry(  # noqa: PLR0913 - the accounting flags are the decision, keyword-only
    conn: Connection[TupleRow],
    lease: Lease,
    error: JobError,
    *,
    delay_s: float,
    refund_attempt: bool,
    count_rate_limit_wait: bool,
    duration_ms: int | None = None,
) -> None:
    """Park the job in `retry_wait` until `delay_s` seconds from the database's now.

    `refund_attempt` gives back the attempt the claim counted (rate limiting is not the job's
    fault); `count_rate_limit_wait` adds one to `rate_limited_waits`. Own tenant transaction.
    Raises `ValueError` for a delay outside `0..MAX_DELAY_S` (before any SQL), `LeaseLost` if the
    lease is stale (nothing is written).
    """
    _check_delay(delay_s)
    fields = _error_fields(error)
    with tenant_tx(conn, lease.tenant_id) as tx:
        _fence(
            tx,
            _RETRY,
            lease,
            delay=delay_s,
            refund=int(refund_attempt),
            wait=int(count_rate_limit_wait),
            **fields,
        )
        _insert_event(tx, lease, Outcome(error.error_class.value), fields, duration_ms)


def fail_job(
    conn: Connection[TupleRow], lease: Lease, error: JobError, *, duration_ms: int | None = None
) -> None:
    """End the job as `failed` at its current step, recording why. Own tenant transaction.

    `attempts` is left as it is. Raises `LeaseLost` if the lease is stale (nothing is written).
    """
    fields = _error_fields(error)
    with tenant_tx(conn, lease.tenant_id) as tx:
        _fence(tx, _FAIL, lease, **fields)
        _insert_event(tx, lease, Outcome(error.error_class.value), fields, duration_ms)


def record_lease_lost(
    conn: Connection[TupleRow], lease: Lease, *, duration_ms: int | None = None
) -> None:
    """Append a `lease_lost` event for a worker that found out it lost its lease.

    Event only: the job row belongs to whoever holds the newer lease and is not touched.
    """
    with tenant_tx(conn, lease.tenant_id) as tx:
        _insert_event(
            tx, lease, Outcome.LEASE_LOST, {**_NO_ERROR, "code": LEASE_LOST_CODE}, duration_ms
        )
