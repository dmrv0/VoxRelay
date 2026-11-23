"""Task 5.2: the extract step stores a `meetings` row (resolved window + frozen booking note).

Real database, real `ExtractStep`, scripted `FakeIntentExtractor`; recordings are seeded with a
masked transcript, the call is at Friday 2027-03-05 11:10 Istanbul. Data is fictional.
"""

from collections.abc import Callable

import pytest

from tests.integration.meetings_fixtures import (
    PHRASE,
    day,
    meeting,
    meeting_rows,
    reply,
    run_extract,
    seed_extractable,
    tuesday_four,
)
from tests.integration.queue_fixtures import job_row
from tests.integration.sqlutil import Conn, scalar
from voxrelay.llm.extract_model import DayType
from voxrelay.llm.fake_extract import FakeIntentExtractor
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import mask_text
from voxrelay.queue.model import Outcome

pytestmark = pytest.mark.db

NOTE = "Requested 2027-03-09 16:00 (Europe/Istanbul)"


def test_meeting_row_from_intent(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_extractable(admin_conn)

    outcome = run_extract(app_conn, connect_app, FakeIntentExtractor([tuesday_four()]))

    assert outcome.outcome is Outcome.OK
    (row,) = meeting_rows(admin_conn)
    assert row["requested_kind"] == "exact"
    assert row["requested_start"].isoformat() == "2027-03-09T13:00:00+00:00"
    assert row["requested_end"] is None
    assert row["requested_phrase"] == mask_text(PHRASE, (), reference_year=2027, pack=TURKISH).text
    assert row["note"] == NOTE
    assert row["status"] == "pending"
    assert row["tried_slots"] == []
    assert row["booked_slot_start"] is None
    assert row["crm_booking_id"] is None


def test_no_meeting_no_row(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_extractable(admin_conn)

    outcome = run_extract(
        app_conn, connect_app, FakeIntentExtractor([reply(meeting("none"), complaint=False)])
    )

    assert outcome.outcome is Outcome.OK
    assert scalar(admin_conn, "SELECT count(*) FROM extractions") == 1
    assert meeting_rows(admin_conn) == []


def test_unresolved_date_needs_follow_up(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_extractable(admin_conn)
    impossible = meeting("window", day(DayType.DATE, day=31, month=11))

    outcome = run_extract(app_conn, connect_app, FakeIntentExtractor([reply(impossible)]))

    assert outcome.outcome is Outcome.OK
    (row,) = meeting_rows(admin_conn)
    assert row["status"] == "needs_follow_up"
    assert row["follow_up_reason"] == "invalid_date"
    assert row["requested_kind"] is None
    assert row["note"] is None


def test_replace_rewrites_meeting(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_extractable(admin_conn)
    run_extract(app_conn, connect_app, FakeIntentExtractor([tuesday_four()]))
    admin_conn.execute("UPDATE extractions SET extractor_version = 999")
    admin_conn.execute("UPDATE jobs SET step = 'extract'::job_step")
    asap = reply(meeting("asap"))

    outcome = run_extract(app_conn, connect_app, FakeIntentExtractor([asap]))

    assert outcome.outcome is Outcome.OK
    (row,) = meeting_rows(admin_conn)
    assert row["requested_kind"] == "asap"
    assert row["requested_start"] is None
    assert row["note"] == "Requested as soon as possible"
    assert row["status"] == "pending"


def test_replace_to_no_meeting_deletes_row(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_extractable(admin_conn)
    run_extract(app_conn, connect_app, FakeIntentExtractor([tuesday_four()]))
    admin_conn.execute("UPDATE extractions SET extractor_version = 999")
    admin_conn.execute("UPDATE jobs SET step = 'extract'::job_step")

    run_extract(
        app_conn, connect_app, FakeIntentExtractor([reply(meeting("none"), complaint=False)])
    )

    assert meeting_rows(admin_conn) == []


def test_note_persisted_before_post(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_extractable(admin_conn)

    run_extract(app_conn, connect_app, FakeIntentExtractor([tuesday_four()]))

    # Committed together with the extraction and the job advance; no CRM call exists yet.
    assert scalar(admin_conn, "SELECT note FROM meetings") == NOTE
    assert scalar(admin_conn, "SELECT count(*) FROM extractions") == 1
    assert job_row(admin_conn, scalar(admin_conn, "SELECT id FROM jobs"))["step"] == "crm_sync"


def test_current_extraction_keeps_meeting_row(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_extractable(admin_conn)
    run_extract(app_conn, connect_app, FakeIntentExtractor([tuesday_four()]))
    before = meeting_rows(admin_conn)
    admin_conn.execute("UPDATE jobs SET step = 'extract'::job_step")
    extractor = FakeIntentExtractor([reply(meeting("asap"))])

    run_extract(app_conn, connect_app, extractor)

    assert extractor.call_count() == 0
    assert meeting_rows(admin_conn) == before
