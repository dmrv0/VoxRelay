"""Task 4.2: the mask step's rarely taken failure branches (real database, fake detector)."""

from collections.abc import Callable
from pathlib import Path

import pytest

from tests.integration.mask_fixtures import (
    entity_rows,
    prepare_transcribed,
    run_mask,
    synth_transcript,
    transcript_row,
)
from tests.integration.queue_fixtures import job_json, job_row
from tests.integration.sqlutil import Conn
from tests.integration.transcribe_fixtures import (
    MARKER,
    default_wav,
    fixed_cipher,
    ingest_files,
    insert_transcript,
)
from tests.mask_data import current_masker_version
from voxrelay.crypto import transcript_aad
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.llm.model import NameRequest
from voxrelay.pii.masker import MaskedSegment, MaskedTranscript
from voxrelay.queue.model import Outcome

pytestmark = pytest.mark.db

LEAKY = "tel 0532 123 45 67"


def test_unreadable_stored_transcript_is_permanent(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    recording = ing.recordings["call_001"]
    sealed = fixed_cipher().seal(
        b"not a transcript " + MARKER.encode(), transcript_aad("demo", recording)
    )
    insert_transcript(
        admin_conn,
        "demo",
        recording,
        raw_ciphertext=sealed.ciphertext,
        raw_nonce=sealed.nonce,
        key_id=sealed.key_id,
    )
    admin_conn.execute("UPDATE jobs SET step = 'mask' WHERE id = %s", (ing.jobs["call_001"],))
    detector = FakeNameDetector()

    outcome = run_mask(app_conn, connect_app, detector)

    assert outcome.outcome is Outcome.PERMANENT
    row = job_row(admin_conn, ing.jobs["call_001"])
    assert (row["state"], row["last_error_code"]) == ("failed", "transcript_invalid")
    assert row["last_error_message"] == "stored transcript unreadable"
    assert MARKER not in str(row)
    assert detector.call_count() == 0


def test_masking_that_left_pii_fails_the_job_and_stores_nothing(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())

    def leaky(*_args: object, **_kwargs: object) -> MaskedTranscript:
        return MaskedTranscript(LEAKY, (MaskedSegment(0.0, 1.0, LEAKY),), ())

    monkeypatch.setattr("voxrelay.steps.mask.mask_source", leaky)

    outcome = run_mask(app_conn, connect_app, FakeNameDetector())

    assert outcome.outcome is Outcome.PERMANENT
    row = job_row(admin_conn, prepared.ing.jobs["call_001"])
    assert (row["step"], row["state"], row["last_error_code"]) == (
        "mask",
        "failed",
        "mask_incomplete",
    )
    assert row["last_error_message"] == "masking left detectable pii"
    assert transcript_row(admin_conn, prepared.ing.recordings["call_001"])["masked_text"] is None
    assert entity_rows(admin_conn) == []


def test_masked_by_someone_else_in_between_is_a_conflict_and_the_retry_skips(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    detector_calls: list[str] = []
    version = current_masker_version()

    def mask_elsewhere(request: NameRequest) -> tuple[str, ...] | None:
        detector_calls.append(request.language)
        # Task 4.4 (M7): "masked by someone else" now means masked with the current masker version.
        admin_conn.execute(
            "UPDATE transcripts SET masked_text = 'x', segments_masked = '[]', masked_at = now(),"
            " masker_version = %s",
            (version,),
        )
        return None

    first = run_mask(app_conn, connect_app, FakeNameDetector(on_call=mask_elsewhere))

    assert first.outcome is Outcome.TRANSIENT
    job = job_row(admin_conn, prepared.ing.jobs["call_001"])
    assert (job["step"], job["state"], job["last_error_code"]) == (
        "mask",
        "retry_wait",
        "unexpected_error",
    )
    assert entity_rows(admin_conn) == []
    second = run_mask(app_conn, connect_app, FakeNameDetector())
    assert second.outcome is Outcome.OK
    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert row["masked_text"] == "x"
    assert len(detector_calls) == 1


# English language pack: the stored transcript's language picks the pack; none means no masking.


@pytest.mark.parametrize("language", ["xq", "xq-SECRETVALUE"])
def test_an_unsupported_transcript_language_fails_before_the_name_detector(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    language: str,
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    admin_conn.execute("UPDATE transcripts SET language = %s", (language,))
    detector = FakeNameDetector()

    outcome = run_mask(app_conn, connect_app, detector)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, prepared.ing.jobs["call_001"])
    assert (job["step"], job["state"], job["last_error_code"]) == (
        "mask",
        "failed",
        "language_unsupported",
    )
    assert job["last_error_message"] == "language not supported"
    assert "SECRETVALUE" not in job_json(admin_conn, prepared.ing.jobs["call_001"])
    assert detector.call_count() == 0
    assert transcript_row(admin_conn, prepared.ing.recordings["call_001"])["masked_text"] is None
    assert entity_rows(admin_conn) == []


def test_a_region_tagged_transcript_is_masked_with_its_pack(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    admin_conn.execute("UPDATE transcripts SET language = 'TR-tr'")
    detector = FakeNameDetector()

    outcome = run_mask(app_conn, connect_app, detector)

    assert outcome.outcome is Outcome.OK
    assert {call.language for call in detector.calls} == {"tr"}
    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert "10000000146" not in row["masked_text"]
    assert "[TCKN]" in row["masked_text"]
