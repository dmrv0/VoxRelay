"""Task 4.5 (H1, L21): the step turns a fixed point that never settles into `mask_incomplete`,
and a masker version never stands without masked text (migration 0008).

Real database, fake name detector, fictional transcripts only.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
from psycopg import errors

from tests.integration.mask_fixtures import (
    entity_rows,
    one_segment_transcript,
    prepare_transcribed,
    run_mask,
    synth_transcript,
    transcript_row,
)
from tests.integration.queue_fixtures import job_row
from tests.integration.sqlutil import Conn, insert_recording
from tests.integration.transcribe_fixtures import fixed_cipher, insert_transcript
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.pii.lang import LanguagePack
from voxrelay.pii.masker import MaskedTranscript, MaskIncomplete
from voxrelay.queue.model import Outcome
from voxrelay.seed import seed_acme

pytestmark = pytest.mark.db


def test_a_text_that_keeps_shifting_fails_the_job_before_the_detector_is_asked(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())

    def never_settles(_text: str, _year: int | None = None, *, pack: LanguagePack) -> str:
        raise MaskIncomplete

    monkeypatch.setattr("voxrelay.steps.mask.premask_for_llm", never_settles)
    detector = FakeNameDetector()

    outcome = run_mask(app_conn, connect_app, detector)

    assert outcome.outcome is Outcome.PERMANENT
    row = job_row(admin_conn, prepared.ing.jobs["call_001"])
    assert (row["step"], row["state"], row["last_error_code"]) == (
        "mask",
        "failed",
        "mask_incomplete",
    )
    assert row["last_error_message"] == "masking left detectable pii"
    assert detector.call_count() == 0
    assert transcript_row(admin_conn, prepared.ing.recordings["call_001"])["masked_text"] is None
    assert entity_rows(admin_conn) == []


def test_a_masker_version_needs_masked_text(admin_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", recording)

    with pytest.raises(errors.CheckViolation) as excinfo:
        admin_conn.execute("UPDATE transcripts SET masker_version = 3")

    assert "transcripts_masker_version_needs_mask" in str(excinfo.value)


def test_a_masker_version_with_masked_text_is_accepted(admin_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", recording)

    admin_conn.execute(
        "UPDATE transcripts SET masked_text = 'x', segments_masked = '[]'::jsonb,"
        " masked_at = now(), masker_version = 3"
    )
    admin_conn.execute(
        "UPDATE transcripts SET masker_version = NULL, masked_text = NULL,"
        " segments_masked = NULL, masked_at = NULL"
    )


BIRTHDAY = "doğum günüm 15.03.1985 ve doğum günü 05.03.2027 tarihinde randevu"


def test_the_step_measures_dates_against_the_year_of_the_recording(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(
        app_conn, admin_conn, connect_app, tmp_path, one_segment_transcript(BIRTHDAY)
    )

    run_mask(app_conn, connect_app, FakeNameDetector())

    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert row["masked_text"] == "doğum günüm [DOB] ve doğum günü 05.03.2027 tarihinde randevu"


def test_a_recording_made_after_new_year_in_istanbul_counts_in_the_new_year(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(
        app_conn, admin_conn, connect_app, tmp_path, one_segment_transcript(BIRTHDAY)
    )
    admin_conn.execute("UPDATE recordings SET recorded_at = '2027-12-31T22:30:00+00'")

    run_mask(app_conn, connect_app, FakeNameDetector())

    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert row["masked_text"] == "doğum günüm [DOB] ve doğum günü [DOB] tarihinde randevu"


def test_the_seed_masks_with_the_year_of_each_seeded_recording(
    app_conn: Conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    years: list[int | None] = []
    empty = MaskedTranscript("x", (), ())

    def capture(
        _source: object, _names: object, *, reference_year: int | None = None, pack: LanguagePack
    ) -> object:
        years.append(reference_year)
        return empty

    monkeypatch.setattr("voxrelay.seed.mask_source", capture)
    monkeypatch.setattr("voxrelay.seed.verify_masked", lambda _text, _year=None, *, pack: None)

    seed_acme(app_conn, fixed_cipher())

    assert years == [2027, 2027, 2027]
