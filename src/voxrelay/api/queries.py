"""SQL and row mapping of the read API. Every function takes a tenant-scoped connection.

The tenant filter is row-level security: the connection is inside `tenant_tx`, so these queries
carry no tenant parameter and cannot be pointed at another tenant. `voxrelay_api` has column-level
SELECT grants only, so every column is named (never `SELECT *`) and only granted ones are used.
Times are converted to `Europe/Istanbul` ISO text; a recording without a job reports `no_job`.
"""

from datetime import datetime
from typing import Any, Final
from zoneinfo import ZoneInfo

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.api.schemas import (
    ComplaintOut,
    JobStatusOut,
    MeetingOut,
    RecordingDetailOut,
    RecordingOut,
    Segment,
    TranscriptOut,
)

ISTANBUL: Final = ZoneInfo("Europe/Istanbul")
NO_JOB: Final = "no_job"

# `COLLATE "C"`: the order does not depend on the database's locale.
_RECORDING_SELECT: Final = """
SELECT r.id, r.external_id, r.recorded_at, r.language, r.channel, t.duration_s,
       (t.masked_text IS NOT NULL),
       j.step::text, j.state::text, j.attempts, j.rate_limited_waits,
       j.last_error_class::text, j.last_error_code, j.next_run_at, j.updated_at
FROM recordings r
LEFT JOIN transcripts t ON t.tenant_id = r.tenant_id AND t.recording_id = r.id
LEFT JOIN jobs j ON j.tenant_id = r.tenant_id AND j.recording_id = r.id
"""
_MEETING_SQL: Final = """
SELECT r.external_id, m.status, m.requested_kind, m.requested_start, m.requested_end,
       m.requested_phrase, m.note, m.booked_slot_start, m.crm_booking_id, m.follow_up_reason,
       m.updated_at
FROM meetings m
JOIN recordings r ON r.tenant_id = m.tenant_id AND r.id = m.recording_id
"""
_COMPLAINT_SQL: Final = """
SELECT r.external_id, c.summary, c.status, c.crm_complaint_id, c.created_at, c.updated_at
FROM complaints c
JOIN recordings r ON r.tenant_id = c.tenant_id AND r.id = c.recording_id
"""
_BY_EXTERNAL_ID: Final = ' ORDER BY r.external_id COLLATE "C"'


def iso(value: datetime | None) -> str | None:
    """`value` as ISO 8601 text to the second in Istanbul time; `None` stays `None`."""
    return None if value is None else _required_iso(value)


def _required_iso(value: datetime) -> str:
    return value.astimezone(ISTANBUL).isoformat(timespec="seconds")


def _status(row: tuple[Any, ...]) -> JobStatusOut:
    step, state, attempts, waits, error_class, error_code, next_run_at, updated_at = row
    if state is None:
        return JobStatusOut(
            step=None,
            state=NO_JOB,
            attempts=0,
            rate_limited_waits=0,
            last_error_class=None,
            last_error_code=None,
            next_run_at=None,
            updated_at=None,
        )
    return JobStatusOut(
        step=step,
        state=state,
        attempts=attempts,
        rate_limited_waits=waits,
        last_error_class=error_class,
        last_error_code=error_code,
        next_run_at=iso(next_run_at),
        updated_at=iso(updated_at),
    )


def _recording(row: tuple[Any, ...]) -> RecordingOut:
    return RecordingOut(
        external_id=row[1],
        recorded_at=_required_iso(row[2]),
        language=row[3],
        channel=row[4],
        duration_s=row[5],
        transcript_masked=row[6],
        status=_status(row[7:]),
    )


def _meeting(row: tuple[Any, ...]) -> MeetingOut:
    return MeetingOut(
        external_id=row[0],
        status=row[1],
        requested_kind=row[2],
        requested_start=iso(row[3]),
        requested_end=iso(row[4]),
        requested_phrase=row[5],
        note=row[6],
        booked_slot_start=iso(row[7]),
        crm_booking_id=row[8],
        follow_up_reason=row[9],
        updated_at=iso(row[10]),
    )


def _complaint(row: tuple[Any, ...]) -> ComplaintOut:
    return ComplaintOut(
        external_id=row[0],
        summary=row[1],
        status=row[2],
        crm_complaint_id=row[3],
        created_at=iso(row[4]),
        updated_at=iso(row[5]),
    )


def list_recordings(conn: Connection[TupleRow]) -> list[RecordingOut]:
    """Every recording of the tenant, by external id."""
    rows = conn.execute(_RECORDING_SELECT + _BY_EXTERNAL_ID).fetchall()
    return [_recording(row) for row in rows]


def get_recording(conn: Connection[TupleRow], external_id: str) -> RecordingDetailOut | None:
    """One recording with its meeting and complaint, or `None` if the tenant has no such id."""
    row = conn.execute(_RECORDING_SELECT + " WHERE r.external_id = %s", (external_id,)).fetchone()
    if row is None:
        return None
    meeting = conn.execute(_MEETING_SQL + " WHERE r.id = %s", (row[0],)).fetchone()
    complaint = conn.execute(_COMPLAINT_SQL + " WHERE r.id = %s", (row[0],)).fetchone()
    return RecordingDetailOut(
        **_recording(row).model_dump(),
        meeting=None if meeting is None else _meeting(meeting),
        complaint=None if complaint is None else _complaint(complaint),
    )


def recording_exists(conn: Connection[TupleRow], external_id: str) -> bool:
    """True if the tenant has a recording with this external id."""
    row = conn.execute("SELECT 1 FROM recordings WHERE external_id = %s", (external_id,))
    return row.fetchone() is not None


def get_transcript(conn: Connection[TupleRow], external_id: str) -> TranscriptOut | None:
    """The masked transcript, or `None` if the recording or its masked text does not exist."""
    row = conn.execute(
        "SELECT r.external_id, t.language, t.duration_s, t.provider, t.model, t.masked_at,"
        " t.masked_text, t.segments_masked FROM recordings r JOIN transcripts t"
        " ON t.tenant_id = r.tenant_id AND t.recording_id = r.id"
        " WHERE r.external_id = %s AND t.masked_text IS NOT NULL",
        (external_id,),
    ).fetchone()
    if row is None:
        return None
    return TranscriptOut(
        external_id=row[0],
        language=row[1],
        duration_s=row[2],
        provider=row[3],
        model=row[4],
        masked_at=_required_iso(row[5]),
        text=row[6],
        segments=[Segment(**segment) for segment in row[7] or []],
    )


def list_meetings(conn: Connection[TupleRow]) -> list[MeetingOut]:
    """Every meeting of the tenant, by recording external id."""
    return [_meeting(row) for row in conn.execute(_MEETING_SQL + _BY_EXTERNAL_ID).fetchall()]


def list_complaints(conn: Connection[TupleRow]) -> list[ComplaintOut]:
    """Every complaint of the tenant, by recording external id."""
    return [_complaint(row) for row in conn.execute(_COMPLAINT_SQL + _BY_EXTERNAL_ID).fetchall()]
