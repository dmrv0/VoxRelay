"""Task 5.2: seed helpers for the `meetings` tests (extraction rows, meeting rows, extract runs).

Local to Task 5.2: seeds a recording with a masked transcript straight through admin SQL, so the
extract step is driven without transcribe/mask. Everything is fictional.
"""

from collections.abc import Callable
from datetime import datetime
from typing import Any, Final, Literal
from uuid import UUID

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from tests.integration.queue_fixtures import insert_job
from tests.integration.sqlutil import Conn, insert_recording
from tests.integration.transcribe_fixtures import insert_transcript, run_registry
from tests.mask_data import current_masker_version
from voxrelay.llm.extract_model import (
    CallExtraction,
    ComplaintIntent,
    DaySpec,
    DayType,
    MeetingIntent,
    Weekday,
)
from voxrelay.llm.fake_extract import FakeIntentExtractor
from voxrelay.queue.model import Step
from voxrelay.queue.worker import RunOutcome
from voxrelay.steps.extract import ExtractStep

Kind = Literal["exact", "window", "asap", "none"]
C1: Final = datetime.fromisoformat("2027-03-05T11:10+03:00")
MASKED: Final = (
    "Merhaba, ben [NAME]. Faturam iki kez kesildi, iade istiyorum. Ayrıca salı saat dörtte "
    "görüşebilir miyiz? Olur, salı dörtte."
)
SUMMARY: Final = "Customer was billed twice and asks for a refund."
PHRASE: Final = "salı saat dörtte"


def day(kind: DayType, **fields: Any) -> DaySpec:
    values: dict[str, Any] = {"weekday": None, "week_offset": None, "day": None, "month": None}
    values.update(fields)
    return DaySpec(type=kind, **values)


def meeting(kind: Kind = "exact", spec: DaySpec | None = None, **fields: Any) -> MeetingIntent:
    values: dict[str, Any] = {
        "time": None,
        "part_of_day": None,
        "qualifier": None,
        "raw_phrase": None,
    }
    values.update(fields)
    return MeetingIntent(kind=kind, day=spec or day(DayType.NONE), **values)


def reply(intent: MeetingIntent, *, complaint: bool = True) -> CallExtraction:
    return CallExtraction(
        meeting=intent,
        complaint=ComplaintIntent(present=complaint, summary=SUMMARY if complaint else None),
    )


def tuesday_four() -> CallExtraction:
    """The brief's `REPLY`: exact, tuesday 04:00, phrase `salı saat dörtte`, one complaint."""
    spec = day(DayType.WEEKDAY, weekday=Weekday.TUESDAY)
    return reply(meeting("exact", spec, time="04:00", raw_phrase=PHRASE))


def seed_extractable(
    admin: Conn,
    tenant_id: str = "demo",
    external_id: str = "call_001",
    *,
    recorded_at: datetime = C1,
    masked_text: str = MASKED,
) -> UUID:
    """A recording at `recorded_at` with a masked transcript and a queued job at `extract`."""
    recording = insert_recording(admin, tenant_id, external_id)
    admin.execute("UPDATE recordings SET recorded_at = %s WHERE id = %s", (recorded_at, recording))
    insert_transcript(
        admin,
        tenant_id,
        recording,
        masked_text=masked_text,
        segments_masked=Jsonb([]),
        masked_at=recorded_at,
        masker_version=current_masker_version(),
    )
    insert_job(admin, tenant_id, recording, step="extract")
    return recording


def insert_extraction(admin: Conn, tenant_id: str, recording: UUID) -> None:
    """A valid `extractions` row (a meeting, no complaint) for a seeded transcript."""
    admin.execute(
        "INSERT INTO extractions (tenant_id, recording_id, provider, model, extractor_version,"
        " masker_version, intent, has_meeting, has_complaint)"
        " VALUES (%s, %s, 'fake', 'fake-extract-1', 1, %s, '{}'::jsonb, true, false)",
        (tenant_id, recording, current_masker_version()),
    )


def seed_extraction(admin: Conn, tenant_id: str = "demo", external_id: str = "call_001") -> UUID:
    """Recording + masked transcript + extraction (no job): the parent of a `meetings` row."""
    recording = insert_recording(admin, tenant_id, external_id)
    insert_transcript(
        admin,
        tenant_id,
        recording,
        masked_text="x",
        segments_masked=Jsonb([]),
        masked_at=C1,
        masker_version=current_masker_version(),
    )
    insert_extraction(admin, tenant_id, recording)
    return recording


def insert_meeting(admin: Conn, tenant_id: str, recording: UUID, **overrides: Any) -> None:
    """A valid pending exact `meetings` row (admin); `overrides` replace single columns."""
    values: dict[str, Any] = {
        "tenant_id": tenant_id,
        "recording_id": recording,
        "requested_kind": "exact",
        "requested_start": datetime.fromisoformat("2027-03-09T16:00+03:00"),
        "note": "Requested 2027-03-09 16:00 (Europe/Istanbul)",
        **overrides,
    }
    columns = ", ".join(values)
    marks = ", ".join(f"%({name})s" for name in values)
    admin.execute(f"INSERT INTO meetings ({columns}) VALUES ({marks})", values)  # noqa: S608


def meeting_rows(admin: Conn) -> list[dict[str, Any]]:
    with admin.cursor(row_factory=dict_row) as cursor:
        return cursor.execute("SELECT * FROM meetings ORDER BY created_at").fetchall()


def run_extract(
    app: Conn, connect: Callable[[], Conn], extractor: FakeIntentExtractor
) -> RunOutcome:
    """One `run_once` pass with a registry that holds only the real `ExtractStep`."""
    return run_registry(app, connect, {Step.EXTRACT: ExtractStep(extractor)})
