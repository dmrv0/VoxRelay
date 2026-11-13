"""Task 8.1 (D1): the real `ExtractStep` with `DemoIntentExtractor` against the real database.

The demo extractor must produce what the drill needs: an `extractions` row the table accepts
(provider `demo`), a window `meetings` row for the call's next week, and a complaint row; and every
recording gets its own rows (nothing is shared or cached between calls). Data is fictional.
"""

from collections.abc import Callable
from datetime import datetime

import pytest

from tests.integration.extract_fixtures import complaint_rows, extraction_rows, run_extract
from tests.integration.meetings_fixtures import meeting_rows, seed_extractable
from tests.integration.sqlutil import Conn
from voxrelay.llm.demo_extract import DemoIntentExtractor
from voxrelay.queue.model import Outcome

pytestmark = pytest.mark.db

CALL_END = datetime.fromisoformat("2027-03-03T12:08+03:00")
TWO = 2
NOTE = "Requested window 2027-03-08 00:00 - 2027-03-15 00:00 (Europe/Istanbul)"


def test_demo_extraction_is_stored_with_meeting_and_complaint(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_extractable(admin_conn, recorded_at=CALL_END)

    outcome = run_extract(app_conn, connect_app, DemoIntentExtractor())

    assert outcome.outcome is Outcome.OK
    (extraction,) = extraction_rows(admin_conn)
    assert (extraction["provider"], extraction["model"]) == ("demo", "demo-extract-1")
    assert extraction["has_meeting"] is True
    assert extraction["has_complaint"] is True
    (meeting,) = meeting_rows(admin_conn)
    assert meeting["requested_kind"] == "window"
    assert meeting["requested_start"].isoformat() == "2027-03-07T21:00:00+00:00"
    assert meeting["requested_end"].isoformat() == "2027-03-14T21:00:00+00:00"
    assert meeting["note"] == NOTE
    assert meeting["status"] == "pending"
    (complaint,) = complaint_rows(admin_conn)
    assert complaint["summary"] == "Synthetic demo complaint."


def test_every_recording_gets_its_own_demo_rows(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_extractable(admin_conn, external_id="call_001", recorded_at=CALL_END, masked_text="a one")
    seed_extractable(admin_conn, external_id="call_002", recorded_at=CALL_END, masked_text="b two")
    extractor = DemoIntentExtractor()

    first = run_extract(app_conn, connect_app, extractor)
    second = run_extract(app_conn, connect_app, extractor)

    assert (first.outcome, second.outcome) == (Outcome.OK, Outcome.OK)
    assert len(extraction_rows(admin_conn)) == TWO
    assert len(meeting_rows(admin_conn)) == TWO
    assert len(complaint_rows(admin_conn)) == TWO
    recording_ids = {row["recording_id"] for row in meeting_rows(admin_conn)}
    assert len(recording_ids) == TWO
