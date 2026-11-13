"""Task 2.1: helpers for the queue tests (seed recordings and jobs, read rows, wait, render logs).

Everything here talks to Postgres through an ADMIN connection (it bypasses RLS on purpose: the
tests need to see and set up rows the way an operator would) and is synthetic: no transcript
text, names or numbers. Used by the tests of Tasks 2.1 to 2.4.
"""

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Final, Literal
from uuid import UUID, uuid4

from psycopg.rows import dict_row

from tests.integration.probes import LogProbe
from tests.integration.sqlutil import Conn, insert_recording, scalar
from voxrelay.logging import JsonFormatter
from voxrelay.queue.claim import claim_next_job
from voxrelay.queue.model import Lease

Moment = datetime | timedelta | None
TimeColumn = Literal["next_run_at", "lease_until"]

POLL_INTERVAL_S: Final = 0.05
TAKE_OVER_TRIES: Final = 100

_INSERT_JOB: Final = """
INSERT INTO jobs (tenant_id, recording_id, step, state, attempts, rate_limited_waits,
                  next_run_at, lease_token, lease_until, locked_by,
                  last_error_class, last_error_code, last_error_message)
VALUES (%(tenant)s, %(recording)s, %(step)s::job_step, %(state)s::job_state, %(attempts)s,
        %(waits)s, COALESCE(%(next_abs)s::timestamptz, now() + %(next_rel)s::interval),
        %(token)s::uuid, CASE WHEN %(running)s::boolean
            THEN COALESCE(%(lease_abs)s::timestamptz, now() + %(lease_rel)s::interval) END,
        %(locked_by)s, %(err_class)s::job_error_class, %(err_code)s, %(err_message)s)
RETURNING id
"""

_NEXT_RUN_SECONDS: Final = "SELECT extract(epoch FROM next_run_at - now()) FROM jobs WHERE id = %s"
_LEASE_SECONDS: Final = "SELECT extract(epoch FROM lease_until - now()) FROM jobs WHERE id = %s"


@dataclass(frozen=True)
class SeededJob:
    """One recording and its job, as inserted by `seed_jobs`."""

    tenant_id: str
    external_id: str
    recording_id: UUID
    job_id: UUID


def _split(moment: Moment, default: timedelta) -> tuple[datetime | None, timedelta]:
    """An absolute moment, or an offset from the database's `now()` (default when `None`)."""
    if isinstance(moment, datetime):
        return moment, timedelta(0)
    return None, default if moment is None else moment


def insert_job(  # noqa: PLR0913 - one keyword per column keeps the call sites readable
    admin: Conn,
    tenant_id: str,
    recording_id: UUID,
    *,
    step: str = "transcribe",
    state: str = "queued",
    attempts: int = 0,
    rate_limited_waits: int = 0,
    next_run_at: Moment = None,
    lease_until: Moment = None,
    locked_by: str | None = None,
    last_error: tuple[str, str, str | None] | None = None,
) -> UUID:
    """Insert a job row directly. `running` gets a random lease token (and `locked_by` w-seed).

    Times are an absolute `datetime` or a `timedelta` relative to the database clock; the default
    `next_run_at` is "now" (due), the default `lease_until` of a running job is one hour ahead.
    """
    next_abs, next_rel = _split(next_run_at, timedelta(0))
    lease_abs, lease_rel = _split(lease_until, timedelta(hours=1))
    running = state == "running"
    err_class, err_code, err_message = last_error or (None, None, None)
    row = admin.execute(
        _INSERT_JOB,
        {
            "running": running,
            "tenant": tenant_id,
            "recording": recording_id,
            "step": step,
            "state": state,
            "attempts": attempts,
            "waits": rate_limited_waits,
            "next_abs": next_abs,
            "next_rel": next_rel,
            "token": uuid4() if running else None,
            "lease_abs": lease_abs,
            "lease_rel": lease_rel,
            "locked_by": (locked_by or "w-seed") if running else None,
            "err_class": err_class,
            "err_code": err_code,
            "err_message": err_message,
        },
    ).fetchone()
    assert row is not None
    new_id = row[0]
    assert isinstance(new_id, UUID)
    return new_id


def seed_jobs(  # noqa: PLR0913 - mirrors the columns the tests vary
    admin: Conn,
    count: int,
    *,
    tenants: Sequence[str] = ("demo",),
    step: str = "transcribe",
    state: str = "queued",
    next_run_at: Moment = None,
) -> list[SeededJob]:
    """Insert `count` recordings (`call_001`, ... per tenant, round robin) with one job each."""
    per_tenant = dict.fromkeys(tenants, 0)
    seeded: list[SeededJob] = []
    for index in range(count):
        tenant_id = tenants[index % len(tenants)]
        per_tenant[tenant_id] += 1
        external_id = f"call_{per_tenant[tenant_id]:03d}"
        recording_id = insert_recording(admin, tenant_id, external_id)
        job_id = insert_job(
            admin, tenant_id, recording_id, step=step, state=state, next_run_at=next_run_at
        )
        seeded.append(SeededJob(tenant_id, external_id, recording_id, job_id))
    return seeded


def job_row(admin: Conn, job_id: UUID) -> dict[str, Any]:
    """Every column of one job (enums come back as plain strings)."""
    with admin.cursor(row_factory=dict_row) as cursor:
        row = cursor.execute("SELECT * FROM jobs WHERE id = %s", (job_id,)).fetchone()
    assert row is not None, "job row does not exist"
    return row


def job_events(admin: Conn, job_id: UUID) -> list[dict[str, Any]]:
    """The job's events in `id` order."""
    with admin.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(
            "SELECT * FROM job_events WHERE job_id = %s ORDER BY id", (job_id,)
        ).fetchall()


def job_json(admin: Conn, job_id: UUID) -> str:
    """The job row and all its events as the database serialises them (for leak scans)."""
    parts = [scalar(admin, "SELECT row_to_json(j)::text FROM jobs AS j WHERE j.id = %s", (job_id,))]
    parts += [
        row[0]
        for row in admin.execute(
            "SELECT row_to_json(e)::text FROM job_events AS e WHERE e.job_id = %s", (job_id,)
        ).fetchall()
    ]
    return "\n".join(str(part) for part in parts)


def count_events(admin: Conn, job_id: UUID, outcome: str | None = None) -> int:
    """How many events the job has (optionally only those with `outcome`)."""
    if outcome is None:
        value = scalar(admin, "SELECT count(*) FROM job_events WHERE job_id = %s", (job_id,))
    else:
        value = scalar(
            admin,
            "SELECT count(*) FROM job_events WHERE job_id = %s AND outcome = %s::job_outcome",
            (job_id, outcome),
        )
    assert isinstance(value, int)
    return value


def count_jobs(admin: Conn, state: str | None = None) -> int:
    """How many jobs exist in total (optionally only in `state`), across tenants."""
    if state is None:
        value = scalar(admin, "SELECT count(*) FROM jobs")
    else:
        value = scalar(admin, "SELECT count(*) FROM jobs WHERE state = %s::job_state", (state,))
    assert isinstance(value, int)
    return value


def force_expire(admin: Conn, job_id: UUID) -> None:
    """Make the job's lease look expired one second ago (what a dead worker leaves behind)."""
    admin.execute(
        "UPDATE jobs SET lease_until = now() - interval '1 second' WHERE id = %s", (job_id,)
    )


def take_over(
    admin: Conn, thief: Conn, job_id: UUID, worker_id: str, lease_seconds: int = 30
) -> Lease:
    """Expire the job's lease and claim it as `worker_id` (what a second worker does to a dead one).

    Retries because the first owner may heartbeat between the expiry and the claim; each retry
    expires the lease again, so this returns as soon as the owner's beat loses the race.
    """
    for _ in range(TAKE_OVER_TRIES):
        force_expire(admin, job_id)
        stolen = claim_next_job(thief, worker_id, lease_seconds)
        if stolen is not None:
            return stolen
        time.sleep(POLL_INTERVAL_S)
    raise AssertionError("could not take the lease over")


def db_now(admin: Conn) -> datetime:
    """The database clock (the only clock that decides leases and retry times)."""
    value = scalar(admin, "SELECT now()")
    assert isinstance(value, datetime)
    return value


def seconds_from_now(admin: Conn, job_id: UUID, column: TimeColumn) -> float:
    """`column - now()` in seconds, computed by the database (negative when in the past)."""
    query = _NEXT_RUN_SECONDS if column == "next_run_at" else _LEASE_SECONDS
    return float(scalar(admin, query, (job_id,)))


def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout_s: float,
    what: str,
    interval_s: float = POLL_INTERVAL_S,
) -> None:
    """Poll `predicate` until it is true; fail with `what` after `timeout_s` seconds."""
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout_s} s waiting for: {what}")
        time.sleep(interval_s)


def log_json(record: logging.LogRecord) -> dict[str, Any]:
    """The record as the real JSON formatter prints it (allow-list applied, scalars only)."""
    parsed = json.loads(JsonFormatter().format(record))
    assert isinstance(parsed, dict)
    return parsed


def logged(probe: LogProbe, event: str) -> list[dict[str, Any]]:
    """Every record of `event` rendered the way it would appear in a log line."""
    return [log_json(record) for record in probe.by_event(event)]
