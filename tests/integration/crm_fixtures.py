"""Task 6.2: fixtures for the CRM sync tests (a recording ready for `crm_sync`, outbox helpers).

Everything goes through ADMIN SQL (it bypasses RLS on purpose) and is fictional. `seed_sync`
builds what the extract step would have left behind: a recording, a masked transcript with a
duration, the extraction, the pending complaint and meeting rows, and a job at `crm_sync`.
`run_sync` drives the real `CrmSyncStep` through `run_once` against a `FakeCrm` (no limiter wait,
no retry sleep).
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final
from uuid import UUID, uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from tests.fakes.crm import FakeCrm, NoopLimiter, make_client
from tests.integration.queue_fixtures import insert_job
from tests.integration.sqlutil import Conn, insert_recording
from tests.integration.transcribe_fixtures import insert_transcript, run_registry
from voxrelay.pii.masker import MASKER_VERSION
from voxrelay.queue.model import Step
from voxrelay.queue.worker import RunOutcome
from voxrelay.scheduling.model import RequestedWindow, RequestKind
from voxrelay.scheduling.resolve import booking_note

C1: Final = datetime.fromisoformat("2027-03-05T11:10+03:00")
SUMMARY: Final = "Customer was billed twice and asks for a refund."
SLOT_0310_09: Final = "2027-03-10T09:00:00+03:00"  # first free start after the 03-09 chain
SLOT_0310_10: Final = "2027-03-10T10:00:00+03:00"
SLOT_0310_11: Final = "2027-03-10T11:00:00+03:00"
SLOT_0305_14: Final = "2027-03-05T14:00:00+03:00"

# (kind, start, end) as ISO strings; `None` start/end where the kind has none.
MeetingSpec = tuple[str, str | None, str | None]
EXACT_0310_10: Final[MeetingSpec] = ("exact", SLOT_0310_10, None)
EXACT_0309_16: Final[MeetingSpec] = ("exact", "2027-03-09T16:00:00+03:00", None)
ASAP: Final[MeetingSpec] = ("asap", None, None)


@dataclass(frozen=True)
class SyncSeed:
    tenant_id: str
    recording_id: UUID
    job_id: UUID
    external_id: str


def _window(spec: MeetingSpec) -> RequestedWindow:
    kind, start, end = spec
    return RequestedWindow(
        RequestKind(kind),
        None if start is None else datetime.fromisoformat(start),
        None if end is None else datetime.fromisoformat(end),
    )


def seed_sync(  # noqa: PLR0913 - one keyword per thing a test varies
    admin: Conn,
    *,
    tenant: str = "demo",
    external_id: str = "call_001",
    recorded_at: datetime = C1,
    duration_s: float = 0.0,
    complaint: str | None = None,
    meeting: MeetingSpec | None = None,
    step: str = "crm_sync",
    state: str = "queued",
    extractor_version: int | None = None,
) -> SyncSeed:
    """A recording with its extraction, complaint/meeting rows (pending) and a job at `step`."""
    recording = insert_recording(admin, tenant, external_id)
    admin.execute("UPDATE recordings SET recorded_at = %s WHERE id = %s", (recorded_at, recording))
    insert_transcript(
        admin,
        tenant,
        recording,
        duration_s=duration_s,
        masked_text="x",
        segments_masked=Jsonb([]),
        masked_at=recorded_at,
        masker_version=MASKER_VERSION,
    )
    version = extractor_version if extractor_version is not None else _current_extractor_version()
    admin.execute(
        "INSERT INTO extractions (tenant_id, recording_id, provider, model, extractor_version,"
        " masker_version, intent, has_meeting, has_complaint, complaint_summary)"
        " VALUES (%s, %s, 'fake', 'fake-extract-1', %s, %s, %s, %s, %s, %s)",
        (
            tenant,
            recording,
            version,
            MASKER_VERSION,
            Jsonb({}),
            meeting is not None,
            complaint is not None,
            complaint,
        ),
    )
    if complaint is not None:
        admin.execute(
            "INSERT INTO complaints (tenant_id, recording_id, summary) VALUES (%s, %s, %s)",
            (tenant, recording, complaint),
        )
    if meeting is not None:
        window = _window(meeting)
        admin.execute(
            "INSERT INTO meetings (tenant_id, recording_id, requested_kind, requested_start,"
            " requested_end, note) VALUES (%s, %s, %s, %s, %s, %s)",
            (tenant, recording, meeting[0], window.start, window.end, booking_note(window)),
        )
    job = insert_job(admin, tenant, recording, step=step, state=state)
    return SyncSeed(tenant, recording, job, external_id)


def _current_extractor_version() -> int:
    from voxrelay.llm.extract_model import EXTRACTOR_VERSION  # noqa: PLC0415

    return int(EXTRACTOR_VERSION)


def insert_crm_action(admin: Conn, tenant_id: str, recording_id: UUID, **overrides: Any) -> UUID:
    """Insert a `crm_actions` row (admin; default a succeeded complaint); `overrides` win."""
    kind = overrides.get("kind", "complaint")
    values: dict[str, Any] = {
        "tenant_id": tenant_id,
        "recording_id": recording_id,
        "kind": kind,
        "slot_start": datetime.fromisoformat(SLOT_0310_10) if kind == "booking" else None,
        "idempotency_key": "vxr-" + uuid4().hex,
        "request_json": "{}",
        "status": "succeeded",
        **overrides,
    }
    columns = ", ".join(values)
    marks = ", ".join(f"%({name})s" for name in values)
    row = admin.execute(
        f"INSERT INTO crm_actions ({columns}) VALUES ({marks}) RETURNING id",  # noqa: S608
        values,
    ).fetchone()
    assert row is not None
    action_id = row[0]
    assert isinstance(action_id, UUID)
    return action_id


def action_rows(admin: Conn) -> list[dict[str, Any]]:
    """Every `crm_actions` row (admin view), oldest first."""
    with admin.cursor(row_factory=dict_row) as cursor:
        return cursor.execute("SELECT * FROM crm_actions ORDER BY created_at, id").fetchall()


def meeting_of(admin: Conn, recording_id: UUID) -> dict[str, Any]:
    with admin.cursor(row_factory=dict_row) as cursor:
        row = cursor.execute(
            "SELECT * FROM meetings WHERE recording_id = %s", (recording_id,)
        ).fetchone()
    assert row is not None
    return row


def complaint_of(admin: Conn, recording_id: UUID) -> dict[str, Any]:
    with admin.cursor(row_factory=dict_row) as cursor:
        row = cursor.execute(
            "SELECT * FROM complaints WHERE recording_id = %s", (recording_id,)
        ).fetchone()
    assert row is not None
    return row


def make_due(admin: Conn, job_id: UUID) -> None:
    """Make a `retry_wait` job claimable now (skips the backoff)."""
    admin.execute("UPDATE jobs SET next_run_at = now() WHERE id = %s", (job_id,))


def sync_step(fake: FakeCrm, limiter: NoopLimiter | None = None, *, max_sends: int = 3) -> Any:
    """The real `CrmSyncStep` on a client over `fake`."""
    from voxrelay.steps.crm_sync import CrmSyncStep  # noqa: PLC0415 - lazy: schema tests need no step

    return CrmSyncStep(make_client(fake, limiter, max_sends=max_sends))


def run_sync(
    app: Conn,
    connect: Callable[[], Conn],
    fake: FakeCrm,
    *,
    limiter: NoopLimiter | None = None,
    max_sends: int = 3,
) -> RunOutcome:
    """One `run_once` pass with a registry that holds only the real `CrmSyncStep`."""
    step = sync_step(fake, limiter, max_sends=max_sends)
    try:
        return run_registry(app, connect, {Step.CRM_SYNC: step})
    finally:
        step.client.close()
