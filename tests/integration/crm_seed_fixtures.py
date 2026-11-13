"""Task 6.3: recordings seeded straight at `crm_sync` (synthetic extraction, complaint, meeting).

The fake extractor reports neither a meeting nor a complaint, so a fake-STT/fake-LLM run would
never reach the CRM; these rows are what the extract step would have left behind. Recording `i`
(1-based, `e2e_001` ...) was made at 2027-03-05 09:00 +03:00 plus 10 minutes per step and lasts
60 s; every 2nd one has a complaint ("Synthetic complaint <i>"), two of every three a meeting whose
kind rotates asap / exact 2027-03-09 16:00 (prebooked) / window 2027-03-08 11:00-18:00.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final
from uuid import UUID

from tests.integration.crm_fixtures import MeetingSpec, seed_sync
from tests.integration.sqlutil import Conn

FIRST_CALL: Final = datetime.fromisoformat("2027-03-05T09:00:00+03:00")
CALL_STEP: Final = timedelta(minutes=10)
CALL_SECONDS: Final = 60.0
MEETING_KINDS: Final[tuple[MeetingSpec, ...]] = (
    ("asap", None, None),
    ("exact", "2027-03-09T16:00:00+03:00", None),
    ("window", "2027-03-08T11:00:00+03:00", "2027-03-08T18:00:00+03:00"),
)
PREBOOKED_STARTS: Final = frozenset(
    {
        "2027-03-05T13:00:00+03:00",
        "2027-03-08T12:00:00+03:00",
        "2027-03-08T13:00:00+03:00",
        "2027-03-09T15:00:00+03:00",
        "2027-03-09T16:00:00+03:00",
        "2027-03-11T09:00:00+03:00",
    }
)


@dataclass(frozen=True)
class SeededCall:
    external_id: str
    call_id: str
    recording_id: UUID
    job_id: UUID
    recorded_at: datetime
    complaint: str | None
    meeting: MeetingSpec | None

    @property
    def ended_at(self) -> datetime:
        return self.recorded_at + timedelta(seconds=CALL_SECONDS)


def seed_at_crm_sync(admin: Conn, tenant: str, n: int) -> list[SeededCall]:
    """Insert `n` recordings (see the module docstring) with a queued `crm_sync` job each."""
    calls: list[SeededCall] = []
    meetings = 0
    for i in range(1, n + 1):
        external_id = f"e2e_{i:03d}"
        recorded_at = FIRST_CALL + (i - 1) * CALL_STEP
        complaint = f"Synthetic complaint {i}" if i % 2 == 0 else None
        meeting: MeetingSpec | None = None
        if i % 3 != 0:
            meeting = MEETING_KINDS[meetings % len(MEETING_KINDS)]
            meetings += 1
        seed = seed_sync(
            admin,
            tenant=tenant,
            external_id=external_id,
            recorded_at=recorded_at,
            duration_s=CALL_SECONDS,
            complaint=complaint,
            meeting=meeting,
        )
        call = f"{tenant}:{external_id}"
        calls.append(
            SeededCall(
                external_id, call, seed.recording_id, seed.job_id, recorded_at, complaint, meeting
            )
        )
    return calls
