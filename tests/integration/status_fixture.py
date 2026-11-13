"""Task 2.3: the recordings/jobs fixture behind the status and reprocess tests.

One demo recording per interesting situation (queued, retry, failed, done, running, no job,
rate-limited) plus an acme failed job that shares demo's `call_001` external id. Synthetic only.
The fixed times exist for rendering; a `parked` fixture moves every non-failed job's next run and
lease one hour ahead of the database clock, so that after a reprocess the reprocessed job is the
only one a claim can return.
"""

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from tests.integration.queue_fixtures import Moment, insert_job
from tests.integration.sqlutil import Conn, insert_recording

PARKED = timedelta(hours=1)
STATUS_MESSAGE = "synthetic status message"


def _at(hour: int, minute: int = 0, second: int = 0) -> datetime:
    return datetime(2027, 3, 16, hour, minute, second, tzinfo=UTC)


def seed_status_fixture(admin: Conn, *, parked: bool = False) -> dict[str, UUID]:
    """Insert the fixture; returns job ids keyed `call_001` ... (demo) and `acme:call_001`."""

    def when(fixed: datetime) -> Moment:
        return PARKED if parked else fixed

    ids: dict[str, UUID] = {}

    def add(external_id: str, tenant_id: str = "demo", **columns: Any) -> None:
        recording = insert_recording(admin, tenant_id, external_id)
        key = external_id if tenant_id == "demo" else f"{tenant_id}:{external_id}"
        ids[key] = insert_job(admin, tenant_id, recording, **columns)

    add("call_001", next_run_at=when(_at(9)))
    add(
        "call_002",
        step="mask",
        state="retry_wait",
        attempts=2,
        last_error=("transient", "http_500", None),
        next_run_at=when(_at(12)),
    )
    add(
        "call_003",
        step="crm_sync",
        state="failed",
        attempts=3,
        rate_limited_waits=2,
        last_error=("permanent", "http_422", STATUS_MESSAGE),
    )
    add("call_004", step="done", state="done", next_run_at=when(_at(9)))
    add(
        "call_005",
        step="extract",
        state="running",
        attempts=1,
        locked_by="w-1",
        lease_until=when(_at(12, 0, 30)),
        next_run_at=when(_at(9)),
    )
    insert_recording(admin, "demo", "call_006")
    add(
        "call_007",
        state="retry_wait",
        rate_limited_waits=4,
        last_error=("rate_limited", "http_429", None),
        next_run_at=when(_at(12, 5)),
    )
    add(
        "call_001",
        tenant_id="acme",
        step="mask",
        state="failed",
        last_error=("permanent", "http_422", None),
    )
    return ids
