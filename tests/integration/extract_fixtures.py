"""Task 5.1: fixtures for the extract-step tests (a recording with a masked transcript, helpers).

`seed_masked` inserts, as admin, a recording, a transcript row with a sealed dummy raw part and the
given `masked_text`, and a job waiting at `extract`: the extract step is driven without running
STT or the mask step (it must never open the raw part). Everything is fictional.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final
from uuid import UUID

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from tests.extract_text import MASKED
from tests.integration.queue_fixtures import insert_job
from tests.integration.sqlutil import Conn, insert_recording
from tests.integration.transcribe_fixtures import insert_transcript, run_registry
from voxrelay.pii.masker import MASKER_VERSION
from voxrelay.queue.model import Step
from voxrelay.queue.worker import RunOutcome

if TYPE_CHECKING:
    from voxrelay.llm.extract_model import IntentExtractor

SEGMENT: Final = "synthetic"


@dataclass(frozen=True)
class Seeded:
    """One recording with a masked transcript and its job."""

    tenant_id: str
    recording_id: UUID
    job_id: UUID


def seed_masked(  # noqa: PLR0913 - one keyword per thing a test varies
    admin: Conn,
    text: str | None = MASKED,
    *,
    tenant: str = "demo",
    external_id: str = "call_001",
    recorded_at: datetime | None = None,
    masker_version: int = MASKER_VERSION,
    step: str = "extract",
) -> Seeded:
    """A recording, its transcript (`text=None`: not masked yet) and a job queued at `step`."""
    recording = insert_recording(admin, tenant, external_id)
    if recorded_at is not None:
        admin.execute(
            "UPDATE recordings SET recorded_at = %s WHERE id = %s", (recorded_at, recording)
        )
    masked: dict[str, Any] = {}
    if text is not None:
        masked = {
            "masked_text": text,
            "masked_at": datetime.now(UTC),
            "segments_masked": Jsonb([]),
            "masker_version": masker_version,
        }
    insert_transcript(admin, tenant, recording, **masked)
    job = insert_job(admin, tenant, recording, step=step)
    return Seeded(tenant, recording, job)


def run_extract(
    app: Conn,
    connect: Callable[[], Conn],
    extractor: "IntentExtractor",
    *,
    max_chars: int | None = None,
) -> RunOutcome:
    """One `run_once` pass with a registry that holds only the real `ExtractStep`."""
    from voxrelay.steps.extract import ExtractStep  # noqa: PLC0415 - lazy: schema tests need no step

    step = ExtractStep(extractor) if max_chars is None else ExtractStep(extractor, max_chars)
    return run_registry(app, connect, {Step.EXTRACT: step})


def insert_extraction(admin: Conn, tenant_id: str, recording_id: UUID, **overrides: Any) -> None:
    """Insert a valid `extractions` row (admin: a complaint with a summary); `overrides` win."""
    values: dict[str, Any] = {
        "tenant_id": tenant_id,
        "recording_id": recording_id,
        "provider": "fake",
        "model": "fake-extract-1",
        "extractor_version": 1,
        "masker_version": MASKER_VERSION,
        "intent": Jsonb({}),
        "has_meeting": False,
        "has_complaint": True,
        "complaint_summary": "Customer was billed twice.",
        **overrides,
    }
    columns = ", ".join(values)
    marks = ", ".join(f"%({name})s" for name in values)
    admin.execute(f"INSERT INTO extractions ({columns}) VALUES ({marks})", values)  # noqa: S608


def insert_complaint(admin: Conn, tenant_id: str, recording_id: UUID, **overrides: Any) -> None:
    """Insert a valid `complaints` row (admin, status pending); `overrides` replace columns."""
    values: dict[str, Any] = {
        "tenant_id": tenant_id,
        "recording_id": recording_id,
        "summary": "Customer was billed twice.",
        **overrides,
    }
    columns = ", ".join(values)
    marks = ", ".join(f"%({name})s" for name in values)
    admin.execute(f"INSERT INTO complaints ({columns}) VALUES ({marks})", values)  # noqa: S608


def extraction_rows(admin: Conn) -> list[dict[str, Any]]:
    """Every `extractions` row (admin view, all columns), oldest first."""
    with admin.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(
            "SELECT * FROM extractions ORDER BY created_at, recording_id"
        ).fetchall()


def complaint_rows(admin: Conn) -> list[dict[str, Any]]:
    """Every `complaints` row (admin view, all columns), oldest first."""
    with admin.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(
            "SELECT * FROM complaints ORDER BY created_at, recording_id"
        ).fetchall()


def extraction_of(admin: Conn, recording_id: UUID) -> dict[str, Any]:
    """The one `extractions` row of a recording (asserted to exist)."""
    rows = [row for row in extraction_rows(admin) if row["recording_id"] == recording_id]
    assert len(rows) == 1, f"expected one extraction, found {len(rows)}"
    return rows[0]


def park_failed(admin: Conn, job_id: UUID) -> None:
    """Make the job `failed` where it stands (what a later step's failure leaves behind)."""
    admin.execute(
        "UPDATE jobs SET state = 'failed', last_error_class = 'permanent',"
        " last_error_code = 'no_handler' WHERE id = %s",
        (job_id,),
    )
