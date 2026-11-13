"""Pure rendering of `job_status` rows: a space-padded text table and JSON (Task 2.3).

No I/O. Times are shown in `Europe/Istanbul` (business time; the database stores `timestamptz`).
Only the error *class and code* are ever shown, never a stored message. Text format: a header line
(`STATUS_COLUMNS`), one line per recording, one summary line. Empty cells are `-`, so `line.split()`
gives exactly eight tokens per row. JSON: a list of objects, `state` is `"no_job"` for a recording
that has no job, times are ISO strings in the same zone or `null`.
"""

import json
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Final
from zoneinfo import ZoneInfo

from voxrelay.queue.jobs import JobStatus
from voxrelay.queue.model import JobState

ISTANBUL: Final = ZoneInfo("Europe/Istanbul")
STATUS_COLUMNS: Final = (
    "RECORDING",
    "STEP",
    "STATE",
    "ATTEMPTS",
    "RL_WAITS",
    "LAST_ERROR",
    "NEXT_RUN_OR_LEASE",
    "WORKER",
)

NO_JOB: Final = "no_job"
_EMPTY: Final = "-"
_GAP: Final = "  "
# The summary lists states in this order; zero counts are left out.
_SUMMARY_ORDER: Final = (
    JobState.QUEUED.value,
    JobState.RUNNING.value,
    JobState.RETRY_WAIT.value,
    JobState.FAILED.value,
    JobState.DONE.value,
    NO_JOB,
)


def format_time(value: datetime | None, tz: ZoneInfo = ISTANBUL) -> str:
    """`value` as ISO text to the second in `tz` (`-` for `None`); naive is a `ValueError`."""
    iso = _iso(value, tz)
    return _EMPTY if iso is None else iso


def _iso(value: datetime | None, tz: ZoneInfo) -> str | None:
    if value is None:
        return None
    if value.utcoffset() is None:
        raise ValueError("naive datetime")
    return value.astimezone(tz).isoformat(timespec="seconds")


def _state(row: JobStatus) -> str:
    return NO_JOB if row.state is None else row.state.value


def _last_error(row: JobStatus) -> str:
    if row.last_error_class is None or row.last_error_code is None:
        return _EMPTY
    return f"{row.last_error_class.value}:{row.last_error_code}"


def _when(row: JobStatus, tz: ZoneInfo) -> str:
    """The next run of a waiting job, the lease end of a running one, else `-`."""
    if row.state in (JobState.QUEUED, JobState.RETRY_WAIT):
        return format_time(row.next_run_at, tz)
    if row.state is JobState.RUNNING:
        return format_time(row.lease_until, tz)
    return _EMPTY


def _cells(row: JobStatus, tz: ZoneInfo) -> tuple[str, ...]:
    return (
        row.external_id,
        _EMPTY if row.step is None else row.step.value,
        _state(row),
        str(row.attempts),
        str(row.rate_limited_waits),
        _last_error(row),
        _when(row, tz),
        row.locked_by or _EMPTY,
    )


def _summary(rows: Sequence[JobStatus]) -> str:
    counts = Counter(_state(row) for row in rows)
    parts = [f"total={len(rows)}"]
    parts += [f"{state}={counts[state]}" for state in _SUMMARY_ORDER if counts[state]]
    return " ".join(parts)


def render_status(rows: Sequence[JobStatus], tz: ZoneInfo = ISTANBUL) -> str:
    """The text table (no trailing newline): header, one line per row, then the summary line."""
    table = [STATUS_COLUMNS, *(_cells(row, tz) for row in rows)]
    widths = [max(len(line[index]) for line in table) for index in range(len(STATUS_COLUMNS))]
    lines = [
        _GAP.join(cell.ljust(width) for cell, width in zip(line, widths, strict=True)).rstrip()
        for line in table
    ]
    return "\n".join([*lines, _summary(rows)])


def status_json(rows: Sequence[JobStatus], tz: ZoneInfo = ISTANBUL) -> str:
    """The rows as a JSON list of objects (see the module docstring); ASCII only."""
    return json.dumps([_as_dict(row, tz) for row in rows], ensure_ascii=True, indent=2)


def _as_dict(row: JobStatus, tz: ZoneInfo) -> dict[str, object]:
    return {
        "external_id": row.external_id,
        "step": None if row.step is None else row.step.value,
        "state": _state(row),
        "attempts": row.attempts,
        "rate_limited_waits": row.rate_limited_waits,
        "last_error_class": None if row.last_error_class is None else row.last_error_class.value,
        "last_error_code": row.last_error_code,
        "next_run_at": _iso(row.next_run_at, tz),
        "lease_until": _iso(row.lease_until, tz),
        "locked_by": row.locked_by,
        "updated_at": _iso(row.updated_at, tz),
    }
