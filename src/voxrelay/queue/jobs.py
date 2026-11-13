"""Job rows: creating them (Task 2.1), reading their status and reprocessing failed ones (2.3).

- `ensure_job` joins the caller's transaction (ingest creates a recording and its job together).
- `job_status` answers "where is every recording?": recordings LEFT JOIN jobs, so a recording
  without a job is still listed (`step`/`state` are `None`).
- `reprocess` / `reprocess_all_failed` put `failed` jobs back on their failed step: `queued`, due
  now, `attempts` and `rate_limited_waits` back to 0, one `reprocess` event per job. The `step` is
  left alone (that is what makes the run resume instead of start over) and so are the
  `last_error_*` columns, so status still says why the job had failed until its next outcome.
  Only `failed` jobs qualify: a queued or running job is already going to be processed, and a done
  one is finished.

Both read paths and the reprocess run in exactly one `tenant_tx`, and the tenant must exist:
a malformed id is `JobsError("invalid_tenant")`, an unknown one `JobsError("unknown_tenant")`.
Errors carry fixed codes only.
"""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final
from uuid import UUID

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.crm.written import CRM_WRITTEN
from voxrelay.db.tenancy import TENANT_ID_RE, require_open_tx, tenant_tx
from voxrelay.logging import get_logger
from voxrelay.queue.model import ErrorClass, JobState, Step

log = get_logger(__name__)

_ENSURE_JOB: Final = """
INSERT INTO jobs (tenant_id, recording_id, step, state)
VALUES (%s, %s, %s::job_step, %s::job_state)
ON CONFLICT (tenant_id, recording_id) DO NOTHING
RETURNING id
"""

_TENANT_EXISTS: Final = "SELECT 1 FROM tenants WHERE id = %s"

# An empty filter means every recording. RLS limits both tables to the tenant of the transaction.
_STATUS: Final = """
SELECT r.external_id, r.id, j.id, j.step, j.state, COALESCE(j.attempts, 0),
       COALESCE(j.rate_limited_waits, 0), j.last_error_class, j.last_error_code,
       j.next_run_at, j.lease_until, j.locked_by, j.updated_at
FROM recordings AS r
LEFT JOIN jobs AS j ON j.tenant_id = r.tenant_id AND j.recording_id = r.id
WHERE cardinality(%(ids)s::text[]) = 0 OR r.external_id = ANY(%(ids)s::text[])
ORDER BY r.external_id
"""

# One statement: the update and its `reprocess` events succeed or fail together. `step` and
# `last_error_*` are not in the SET list on purpose.
_REPROCESS: Final = """
WITH reset AS (
    UPDATE jobs AS j
       SET state = 'queued', attempts = 0, rate_limited_waits = 0, next_run_at = now(),
           updated_at = now()
      FROM recordings AS r
     WHERE r.tenant_id = j.tenant_id AND r.id = j.recording_id AND j.state = 'failed'
       AND (%(every)s::boolean OR r.external_id = ANY(%(ids)s::text[]))
    RETURNING r.external_id, j.id AS job_id, j.tenant_id, j.recording_id, j.step
), events AS (
    INSERT INTO job_events (tenant_id, job_id, step, attempt, outcome)
    SELECT tenant_id, job_id, step, 0, 'reprocess' FROM reset
)
SELECT external_id, job_id, recording_id, step FROM reset
"""

# `cli reprocess --from-step`: back to an earlier step, for failed and for finished jobs. `step` is
# set to the target (an enum comparison follows the declaration order of `job_step`), so only a
# step the job has reached is a valid target; a running or queued job is never touched. A rewind
# to `mask` or `extract` is refused (reported `not_rewindable`, nothing changed) once the
# recording has CRM writes (`CRM_WRITTEN`): re-extracting could change what the CRM already has.
# `crm_sync` stays allowed, it re-reads the stored outcomes and sends nothing new.
_REWIND: Final = f"""
WITH reset AS (
    UPDATE jobs AS j
       SET step = %(step)s::job_step, state = 'queued', attempts = 0, rate_limited_waits = 0,
           next_run_at = now(), updated_at = now()
      FROM recordings AS r
     WHERE r.tenant_id = j.tenant_id AND r.id = j.recording_id
       AND j.state IN ('failed', 'done') AND %(step)s::job_step <= j.step
       AND (%(every)s::boolean OR r.external_id = ANY(%(ids)s::text[]))
       AND (%(step)s::job_step = 'crm_sync' OR NOT {CRM_WRITTEN})
    RETURNING r.external_id, j.id AS job_id, j.tenant_id, j.recording_id, j.step
), events AS (
    INSERT INTO job_events (tenant_id, job_id, step, attempt, outcome)
    SELECT tenant_id, job_id, step, 0, 'reprocess' FROM reset
)
SELECT external_id, job_id, recording_id, step FROM reset
"""  # noqa: S608 - CRM_WRITTEN is a constant fragment; every value is a bound parameter

REWIND_STEPS: Final = (Step.MASK, Step.EXTRACT, Step.CRM_SYNC)

_STATES_OF: Final = """
SELECT r.external_id, j.state
FROM recordings AS r
LEFT JOIN jobs AS j ON j.tenant_id = r.tenant_id AND j.recording_id = r.id
WHERE r.external_id = ANY(%(ids)s::text[])
"""


class JobsError(Exception):
    """A status or reprocess request was rejected. `code` is a fixed identifier.

    Codes: `invalid_tenant` (malformed tenant id), `unknown_tenant` (no such tenant),
    `invalid_step` (a rewind target that is not a step after `transcribe`). The message
    is the code: never the offending value.
    """

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class JobStatus:
    """One recording and its job (`job_id`, `step` and `state` are `None` without a job)."""

    external_id: str
    recording_id: UUID
    job_id: UUID | None
    step: Step | None
    state: JobState | None
    attempts: int
    rate_limited_waits: int
    last_error_class: ErrorClass | None
    last_error_code: str | None
    next_run_at: datetime | None
    lease_until: datetime | None
    locked_by: str | None
    updated_at: datetime | None


@dataclass(frozen=True)
class ReprocessResult:
    """What happened to one requested recording.

    `reason` is `None` when the job was put back on `step`; otherwise `unknown_recording` (no such
    recording), `no_job` (the recording has no job), `not_failed` (`state` is where it is) or, for
    a rewind, `not_rewindable` (not failed or done, or it never reached that step).
    """

    external_id: str
    reprocessed: bool
    step: Step | None
    reason: str | None
    state: JobState | None


@dataclass(frozen=True)
class _Reset:
    external_id: str
    job_id: UUID
    recording_id: UUID
    step: Step


def ensure_job(
    tx: Connection[TupleRow], tenant_id: str, recording_id: UUID, *, step: Step = Step.TRANSCRIBE
) -> bool:
    """Create the recording's job unless it has one; `True` if a row was inserted.

    Joins the caller's open transaction (`TenantContextError` otherwise), so a recording and its
    job are stored together or not at all. An existing job is never touched: re-ingesting does not
    reset a job that failed or finished. A job created at `Step.DONE` is born `done` (never
    claimable); any other step starts `queued` and due. The tenant context of `tx` must be
    `tenant_id` (row-level security rejects anything else).
    """
    require_open_tx(tx)
    state = JobState.DONE if step is Step.DONE else JobState.QUEUED
    row = tx.execute(_ENSURE_JOB, (tenant_id, recording_id, step, state)).fetchone()
    return row is not None


@contextmanager
def _tenant_scope(conn: Connection[TupleRow], tenant_id: str) -> Iterator[Connection[TupleRow]]:
    """A `tenant_tx` for a tenant that exists; `JobsError` before anything is read or written."""
    if TENANT_ID_RE.match(tenant_id) is None:
        raise JobsError("invalid_tenant")
    with tenant_tx(conn, tenant_id) as tx:
        if tx.execute(_TENANT_EXISTS, (tenant_id,)).fetchone() is None:
            raise JobsError("unknown_tenant")
        yield tx


def _status_row(row: TupleRow) -> JobStatus:
    return JobStatus(
        external_id=row[0],
        recording_id=row[1],
        job_id=row[2],
        step=None if row[3] is None else Step(row[3]),
        state=None if row[4] is None else JobState(row[4]),
        attempts=row[5],
        rate_limited_waits=row[6],
        last_error_class=None if row[7] is None else ErrorClass(row[7]),
        last_error_code=row[8],
        next_run_at=row[9],
        lease_until=row[10],
        locked_by=row[11],
        updated_at=row[12],
    )


def job_status(
    conn: Connection[TupleRow], tenant_id: str, external_ids: Sequence[str] = ()
) -> list[JobStatus]:
    """Every recording of `tenant_id` with its job, ordered by `external_id`.

    `external_ids` narrows the list (an empty filter means all; an id that matches nothing is
    simply absent). A recording without a job is included with `job_id`, `step` and `state` set to
    `None` and zero counters. One transaction; `conn` must have none open. Raises `JobsError` for
    a malformed or unknown tenant.
    """
    with _tenant_scope(conn, tenant_id) as tx:
        rows = tx.execute(_STATUS, {"ids": list(external_ids)}).fetchall()
    return [_status_row(row) for row in rows]


def _reset_failed(tx: Connection[TupleRow], ids: Sequence[str], *, every: bool) -> list[_Reset]:
    params: dict[str, Any] = {"ids": list(ids), "every": every}
    rows = tx.execute(_REPROCESS, params).fetchall()
    return [_Reset(row[0], row[1], row[2], Step(row[3])) for row in rows]


def _log_reset(tenant_id: str, resets: Sequence[_Reset]) -> None:
    for reset in resets:
        log.info(
            "job.reprocessed",
            extra={
                "job_id": str(reset.job_id),
                "tenant_id": tenant_id,
                "recording_id": str(reset.recording_id),
                "step": reset.step.value,
            },
        )


def _result(
    external_id: str,
    reset: Mapping[str, Step],
    states: Mapping[str, str | None],
    refused: str = "not_failed",
) -> ReprocessResult:
    """Why `external_id` was or was not put back, from what the transaction saw."""
    if external_id in reset:
        return ReprocessResult(external_id, True, reset[external_id], None, None)
    if external_id not in states:
        return ReprocessResult(external_id, False, None, "unknown_recording", None)
    state = states[external_id]
    if state is None:
        return ReprocessResult(external_id, False, None, "no_job", None)
    return ReprocessResult(external_id, False, None, refused, JobState(state))


def reprocess(
    conn: Connection[TupleRow], tenant_id: str, external_ids: Sequence[str]
) -> list[ReprocessResult]:
    """Put the failed jobs among `external_ids` back on their step; report every id.

    One result per distinct id, in input order (a repeated id is reported once). A failed job
    becomes `queued` and due now with both counters at 0 and one `reprocess` event; its `step` and
    `last_error_*` are kept. Any other id is rejected, nothing is changed for it: `not_failed`
    (queued, running, retry_wait or done; `state` says which), `no_job`, `unknown_recording`.
    One transaction. Raises `JobsError` for a malformed or unknown tenant.
    """
    ids = list(dict.fromkeys(external_ids))
    with _tenant_scope(conn, tenant_id) as tx:
        resets = _reset_failed(tx, ids, every=False)
        states = dict(tx.execute(_STATES_OF, {"ids": ids}).fetchall())
    _log_reset(tenant_id, resets)
    by_id = {reset.external_id: reset.step for reset in resets}
    return [_result(external_id, by_id, states) for external_id in ids]


def reprocess_all_failed(conn: Connection[TupleRow], tenant_id: str) -> list[ReprocessResult]:
    """Put every failed job of `tenant_id` back on its step; results ordered by `external_id`.

    Empty when nothing is failed. Same effects as `reprocess`; one transaction. Raises
    `JobsError` for a malformed or unknown tenant.
    """
    with _tenant_scope(conn, tenant_id) as tx:
        resets = _reset_failed(tx, [], every=True)
    _log_reset(tenant_id, resets)
    ordered = sorted(resets, key=lambda reset: reset.external_id)
    return [ReprocessResult(reset.external_id, True, reset.step, None, None) for reset in ordered]


def _rewind(
    conn: Connection[TupleRow], tenant_id: str, ids: Sequence[str], step: Step, *, every: bool
) -> tuple[list[_Reset], dict[str, str | None]]:
    if step not in REWIND_STEPS:
        raise JobsError("invalid_step")
    params: dict[str, Any] = {"ids": list(ids), "every": every, "step": step}
    with _tenant_scope(conn, tenant_id) as tx:
        rows = tx.execute(_REWIND, params).fetchall()
        states = dict(tx.execute(_STATES_OF, {"ids": list(ids)}).fetchall())
    resets = [_Reset(row[0], row[1], row[2], Step(row[3])) for row in rows]
    _log_reset(tenant_id, resets)
    return resets, states


def rewind(
    conn: Connection[TupleRow], tenant_id: str, external_ids: Sequence[str], step: Step
) -> list[ReprocessResult]:
    """Put failed or done jobs among `external_ids` back on `step` (`mask`, `extract`, `crm_sync`).

    Same effects as `reprocess` (queued, due now, counters at 0, one `reprocess` event on `step`),
    but the job's own step is replaced by the earlier `step`, so a finished job is processed again
    from there. A job that is not failed or done, or never reached `step`, is refused as
    `not_rewindable`. Raises `JobsError` for a bad tenant or step.
    """
    ids = list(dict.fromkeys(external_ids))
    resets, states = _rewind(conn, tenant_id, ids, step, every=False)
    by_id = {reset.external_id: reset.step for reset in resets}
    return [_result(external_id, by_id, states, "not_rewindable") for external_id in ids]


def rewind_all(conn: Connection[TupleRow], tenant_id: str, step: Step) -> list[ReprocessResult]:
    """Rewind every failed or done job of `tenant_id` that reached `step`; ordered by `external_id`.

    Jobs that cannot be rewound are skipped silently (there is no id to refuse). Empty when none
    qualifies.
    """
    resets, _ = _rewind(conn, tenant_id, [], step, every=True)
    ordered = sorted(resets, key=lambda reset: reset.external_id)
    return [ReprocessResult(reset.external_id, True, reset.step, None, None) for reset in ordered]
