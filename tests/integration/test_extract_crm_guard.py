"""Task 6.2: the extract step never replaces an extraction whose actions reached the CRM.

The check runs twice: before the LLM call (so no quota is spent) and again inside the fenced
transaction of `persist` (a row may appear while the model is answering).
"""

from collections.abc import Callable
from typing import Any

import pytest

from tests.integration.crm_fixtures import (
    ASAP,
    SUMMARY,
    action_rows,
    complaint_of,
    insert_crm_action,
    meeting_of,
    seed_sync,
)
from tests.integration.extract_fixtures import extraction_rows, run_extract
from tests.integration.meetings_fixtures import meeting, reply
from tests.integration.queue_fixtures import job_row
from tests.integration.sqlutil import Conn, scalar
from voxrelay.llm.extract_model import CallExtraction, ExtractRequest
from voxrelay.llm.fake_extract import FakeIntentExtractor
from voxrelay.queue.model import Outcome

pytestmark = pytest.mark.db

STALE_VERSION = 999
GUARD_CODE = "not_rewindable"


def _stale(admin: Conn) -> Any:
    """A recording at `extract` whose stored extraction is stale (`extractor_version = 999`)."""
    return seed_sync(
        admin,
        complaint=SUMMARY,
        meeting=ASAP,
        step="extract",
        extractor_version=STALE_VERSION,
    )


def _snapshot(admin: Conn, recording: Any) -> tuple[Any, ...]:
    return (
        extraction_rows(admin),
        meeting_of(admin, recording),
        complaint_of(admin, recording),
    )


def _written(admin: Conn, how: str, seed: Any) -> None:
    if how == "action":
        insert_crm_action(admin, "demo", seed.recording_id)
    elif how == "booked":
        admin.execute(
            "UPDATE meetings SET status = 'booked', booked_slot_start = now(),"
            " crm_booking_id = 'bk_x' WHERE recording_id = %s",
            (seed.recording_id,),
        )
    else:
        admin.execute(
            "UPDATE complaints SET status = 'created', crm_complaint_id = 'cp_x'"
            " WHERE recording_id = %s",
            (seed.recording_id,),
        )


@pytest.mark.parametrize("how", ["action", "booked", "created"])
def test_extract_refuses_before_llm_call(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], how: str
) -> None:
    seed = _stale(admin_conn)
    _written(admin_conn, how, seed)
    extractor = FakeIntentExtractor([reply(meeting("asap"))])
    before = _snapshot(admin_conn, seed.recording_id)

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.PERMANENT
    assert extractor.call_count() == 0  # refused before any model call
    job = job_row(admin_conn, seed.job_id)
    assert (job["step"], job["state"], job["last_error_code"]) == ("extract", "failed", GUARD_CODE)
    assert job["last_error_class"] == "permanent"
    assert _snapshot(admin_conn, seed.recording_id) == before


def test_a_current_extraction_with_crm_writes_is_skipped_not_refused(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, complaint=SUMMARY, meeting=ASAP, step="extract")
    insert_crm_action(admin_conn, "demo", seed.recording_id)
    extractor = FakeIntentExtractor()

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.OK
    assert extractor.call_count() == 0
    assert job_row(admin_conn, seed.job_id)["step"] == "crm_sync"


def test_a_stale_extraction_without_crm_writes_is_replaced(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = _stale(admin_conn)
    extractor = FakeIntentExtractor([reply(meeting("asap"), complaint=False)])

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.OK
    assert extractor.call_count() == 1
    assert scalar(admin_conn, "SELECT count(*) FROM complaints") == 0
    assert job_row(admin_conn, seed.job_id)["step"] == "crm_sync"


def test_extract_persist_rechecks_in_fenced_tx(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = _stale(admin_conn)  # nothing written yet when the step starts
    before = _snapshot(admin_conn, seed.recording_id)

    def write_meanwhile(request: ExtractRequest) -> CallExtraction | None:
        insert_crm_action(admin_conn, "demo", seed.recording_id)  # committed during the call
        return None

    extractor = FakeIntentExtractor(
        [reply(meeting("asap"), complaint=False)], on_call=write_meanwhile
    )

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.PERMANENT
    assert extractor.call_count() == 1
    job = job_row(admin_conn, seed.job_id)
    assert (job["step"], job["state"], job["last_error_code"]) == ("extract", "failed", GUARD_CODE)
    assert _snapshot(admin_conn, seed.recording_id) == before  # rolled back: nothing replaced
    assert len(action_rows(admin_conn)) == 1
