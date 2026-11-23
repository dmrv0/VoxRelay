"""Task 5.1: the real `extract` step driven by the worker (fake extractor, no network).

Recordings are seeded with an already-masked fictional transcript (`tests.extract_data`); the
step must read `masked_text` only, call the extractor outside any transaction, re-mask what comes
back and store `extractions` (+ `complaints`) together with the job advance.
"""

import dataclasses
import inspect
import signal
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

import voxrelay.steps.extract as extract_module
from tests.cli_util import run_cli
from tests.extract_data import (
    MASKED,
    PHRASE,
    REPLY,
    SUMMARY,
    fragments,
    no_meeting_no_complaint,
    reply,
)
from tests.integration.extract_fixtures import (
    complaint_rows,
    extraction_of,
    extraction_rows,
    park_failed,
    run_extract,
    seed_masked,
)
from tests.integration.mask_fixtures import one_segment_transcript, prepare_transcribed, run_mask
from tests.integration.probes import LogProbe, leaked
from tests.integration.proc_util import spawn
from tests.integration.queue_fixtures import (
    job_json,
    job_row,
    logged,
    seconds_from_now,
    seed_jobs,
    take_over,
    wait_until,
)
from tests.integration.sqlutil import Conn, scalar
from tests.integration.transcribe_fixtures import (
    TEST_KEY_B64,
    default_wav,
    ingest_files,
)
from voxrelay.llm.extract_model import EXTRACTOR_VERSION, CallExtraction, ExtractRequest
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.llm.fake_extract import FakeIntentExtractor
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import MASKER_VERSION, mask_text
from voxrelay.queue.errors import PermanentError, RateLimitedError, StepError, TransientError
from voxrelay.queue.jobs import rewind
from voxrelay.queue.model import Outcome, Step
from voxrelay.steps.extract import ExtractStep
from voxrelay.stt.fake import SYNTHETIC_TEXT

pytestmark = pytest.mark.db

EXIT_OK = 0
WAIT_S = 15.0
START_S = 10.0
EXIT_S = 10.0
RATE_LIMIT_HINT_S = 30.0
MIN_FRAGMENT = 8
LEAK_FRAGMENTS = (*fragments(MASKED), *fragments(SUMMARY), *fragments(PHRASE))
NEW_YEAR_RECORDED_AT = datetime(2027, 12, 31, 22, 30, tzinfo=UTC)  # 2028-01-01 01:30 Istanbul


def _dump(value: CallExtraction) -> dict[str, Any]:
    return value.model_dump(mode="json")


def _transcript_masker_version(admin: Conn) -> int:
    value = scalar(admin, "SELECT masker_version FROM transcripts")
    assert isinstance(value, int)
    return value


def test_extract_stores_intent_and_summary(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seeded = seed_masked(admin_conn)

    outcome = run_extract(app_conn, connect_app, FakeIntentExtractor([REPLY]))

    assert outcome.outcome is Outcome.OK
    job = job_row(admin_conn, seeded.job_id)
    assert (job["step"], job["state"]) == ("crm_sync", "queued")
    row = extraction_of(admin_conn, seeded.recording_id)
    assert (row["tenant_id"], row["provider"], row["model"]) == ("demo", "fake", "fake-extract-1")
    assert (row["has_meeting"], row["has_complaint"]) == (True, True)
    assert (row["extractor_version"], row["masker_version"]) == (
        EXTRACTOR_VERSION,
        MASKER_VERSION,
    )
    assert row["intent"] == _dump(REPLY)  # the summary has nothing to re-mask here
    assert row["complaint_summary"] == SUMMARY
    (complaint,) = complaint_rows(admin_conn)
    assert (complaint["tenant_id"], complaint["recording_id"]) == ("demo", seeded.recording_id)
    assert (complaint["status"], complaint["crm_complaint_id"]) == ("pending", None)
    assert complaint["summary"] == row["complaint_summary"] == SUMMARY


def test_summary_from_masked_text_only(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seeded = seed_masked(admin_conn)
    admin_conn.execute("UPDATE transcripts SET raw_ciphertext = decode(repeat('ff', 32), 'hex')")
    seen: list[ExtractRequest] = []

    def record(request: ExtractRequest) -> CallExtraction | None:
        seen.append(request)
        return None

    outcome = run_extract(app_conn, connect_app, FakeIntentExtractor([REPLY], on_call=record))

    assert outcome.outcome is Outcome.OK  # the garbage raw part was never opened
    (request,) = seen
    stored = scalar(admin_conn, "SELECT masked_text FROM transcripts")
    assert request.text == stored == MASKED
    assert (request.recording_id, request.language) == (seeded.recording_id, "tr")
    assert {field.name for field in dataclasses.fields(ExtractStep)} == {"extractor", "max_chars"}
    assert not hasattr(extract_module, "TranscriptCipher")
    selects = [
        value
        for value in vars(extract_module).values()
        if isinstance(value, str) and "select" in value.lower() and "transcripts" in value.lower()
    ]
    assert selects, "the step reads the transcript with a SELECT constant"
    assert all("raw_" not in sql.lower() for sql in selects)
    assert "voxrelay.crypto" not in inspect.getsource(extract_module)


def test_summary_is_remasked(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    summary = "Customer Zeynep Kaya, phone 0532 123 45 67, TC 10000000146, was billed twice."
    phrase = "Zeynep Hanım salı dörtte"
    seeded = seed_masked(admin_conn)

    outcome = run_extract(
        app_conn, connect_app, FakeIntentExtractor([reply(summary=summary, phrase=phrase)])
    )

    assert outcome.outcome is Outcome.OK
    row = extraction_of(admin_conn, seeded.recording_id)
    stored = row["complaint_summary"]
    assert "[PHONE]" in stored
    assert "[TCKN]" in stored
    assert leaked(stored, ("0532", "10000000146", "123 45 67")) == []
    assert stored == mask_text(summary, (), reference_year=2027, pack=TURKISH).text
    stored_phrase = row["intent"]["meeting"]["raw_phrase"]
    assert "[NAME]" in stored_phrase
    assert "Zeynep" not in stored_phrase
    assert stored_phrase == mask_text(phrase, (), reference_year=2027, pack=TURKISH).text
    assert row["intent"]["complaint"]["summary"] == stored
    (complaint,) = complaint_rows(admin_conn)
    assert complaint["summary"] == stored


def test_summary_persisted_before_post(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    """Part 1 (R6): the frozen summary is committed with the job advance; no CRM call exists."""
    seeded = seed_masked(admin_conn)

    run_extract(app_conn, connect_app, FakeIntentExtractor([REPLY]))

    # `admin_conn` is a separate session: it only sees what has been committed.
    assert extraction_of(admin_conn, seeded.recording_id)["complaint_summary"] == SUMMARY
    (complaint,) = complaint_rows(admin_conn)
    assert (complaint["summary"], complaint["status"]) == (SUMMARY, "pending")
    assert job_row(admin_conn, seeded.job_id)["step"] == "crm_sync"


def test_reference_year_from_recorded_at(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    summary = "doğum günü 15.03.2027"
    seeded = seed_masked(admin_conn, recorded_at=NEW_YEAR_RECORDED_AT)
    in_2028 = mask_text(summary, (), reference_year=2028, pack=TURKISH).text
    assert (
        in_2028 != mask_text(summary, (), reference_year=2027, pack=TURKISH).text
    )  # the fixture bites
    assert "[DOB]" in in_2028

    outcome = run_extract(app_conn, connect_app, FakeIntentExtractor([reply(summary=summary)]))

    assert outcome.outcome is Outcome.OK
    assert extraction_of(admin_conn, seeded.recording_id)["complaint_summary"] == in_2028


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_transcript_extracts_nothing(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], text: str
) -> None:
    seeded = seed_masked(admin_conn, text)
    extractor = FakeIntentExtractor([REPLY])

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.OK
    assert extractor.call_count() == 0
    row = extraction_of(admin_conn, seeded.recording_id)
    assert (row["has_meeting"], row["has_complaint"]) == (False, False)
    assert row["complaint_summary"] is None
    assert row["intent"] == _dump(CallExtraction.empty())
    assert complaint_rows(admin_conn) == []
    assert job_row(admin_conn, seeded.job_id)["step"] == "crm_sync"


@pytest.mark.parametrize(
    ("limit", "outcome"),
    [(50, Outcome.OK), (51, Outcome.PERMANENT)],
)
def test_too_long_is_permanent(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    limit: int,
    outcome: Outcome,
) -> None:
    seeded = seed_masked(admin_conn, "a" * limit)
    extractor = FakeIntentExtractor()

    result = run_extract(app_conn, connect_app, extractor, max_chars=50)

    assert result.outcome is outcome
    job = job_row(admin_conn, seeded.job_id)
    if outcome is Outcome.OK:
        assert (job["step"], extractor.call_count()) == ("crm_sync", 1)
        return
    assert (job["step"], job["state"]) == ("extract", "failed")
    assert (job["last_error_class"], job["last_error_code"]) == ("permanent", "transcript_too_long")
    assert extractor.call_count() == 0
    assert extraction_rows(admin_conn) == []


def test_not_masked_is_permanent(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seeded = seed_masked(admin_conn, None)
    extractor = FakeIntentExtractor()

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, seeded.job_id)
    assert (job["step"], job["state"], job["last_error_code"]) == (
        "extract",
        "failed",
        "transcript_not_masked",
    )
    assert extractor.call_count() == 0
    assert extraction_rows(admin_conn) == []


@pytest.mark.parametrize("language", ["xq", "xq-SECRETVALUE"])
def test_unsupported_language_is_permanent_before_the_llm(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], language: str
) -> None:
    seeded = seed_masked(admin_conn)
    admin_conn.execute("UPDATE transcripts SET language = %s", (language,))
    extractor = FakeIntentExtractor([REPLY])

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, seeded.job_id)
    assert (job["step"], job["state"], job["last_error_code"]) == (
        "extract",
        "failed",
        "language_unsupported",
    )
    assert job["last_error_message"] == "language not supported"
    assert "SECRETVALUE" not in job_json(admin_conn, seeded.job_id)
    assert extractor.call_count() == 0
    assert extraction_rows(admin_conn) == []


def test_the_extractor_gets_the_primary_subtag(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_masked(admin_conn)
    admin_conn.execute("UPDATE transcripts SET language = 'TR-tr'")
    extractor = FakeIntentExtractor([REPLY])

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.OK
    assert [call.language for call in extractor.calls] == ["tr"]


def test_transcript_missing_is_permanent(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1, step="extract")[0]
    extractor = FakeIntentExtractor()

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.PERMANENT
    row = job_row(admin_conn, job.job_id)
    assert (row["step"], row["state"]) == ("extract", "failed")
    assert (row["last_error_class"], row["last_error_code"]) == ("permanent", "transcript_missing")
    assert extractor.call_count() == 0


@pytest.mark.parametrize(
    ("error", "outcome", "state", "attempts", "waits", "code"),
    [
        pytest.param(
            TransientError("http_503"), Outcome.TRANSIENT, "retry_wait", 1, 0, "http_503", id="5xx"
        ),
        pytest.param(
            RateLimitedError("http_429", retry_after_s=RATE_LIMIT_HINT_S),
            Outcome.RATE_LIMITED,
            "retry_wait",
            0,
            1,
            "http_429",
            id="429",
        ),
        pytest.param(
            PermanentError("llm_bad_response"),
            Outcome.PERMANENT,
            "failed",
            1,
            0,
            "llm_bad_response",
            id="bad-response",
        ),
    ],
)
def test_llm_failure_stores_nothing(  # noqa: PLR0913, PLR0917 - one per column
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    error: StepError,
    outcome: Outcome,
    state: str,
    attempts: int,
    waits: int,
    code: str,
) -> None:
    seeded = seed_masked(admin_conn)

    result = run_extract(app_conn, connect_app, FakeIntentExtractor([error]))

    assert result.outcome is outcome
    job = job_row(admin_conn, seeded.job_id)
    assert (job["step"], job["state"]) == ("extract", state)
    assert (job["attempts"], job["rate_limited_waits"]) == (attempts, waits)
    assert job["last_error_code"] == code
    if outcome is Outcome.RATE_LIMITED:
        assert seconds_from_now(admin_conn, seeded.job_id, "next_run_at") >= RATE_LIMIT_HINT_S - 1
    assert extraction_rows(admin_conn) == []
    assert complaint_rows(admin_conn) == []


def test_no_transaction_open_during_llm_call(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_masked(admin_conn)
    seen: dict[str, Any] = {}

    def inspect_connection(request: ExtractRequest) -> CallExtraction | None:
        seen["status"] = app_conn.info.transaction_status
        seen["state"] = scalar(
            admin_conn,
            "SELECT state FROM pg_stat_activity WHERE pid = %s",
            (app_conn.info.backend_pid,),
        )
        return None

    outcome = run_extract(app_conn, connect_app, FakeIntentExtractor(on_call=inspect_connection))

    assert outcome.outcome is Outcome.OK
    assert seen["status"].name == "IDLE"
    assert seen["state"] == "idle"


def test_lease_lost_during_llm_stores_nothing(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seeded = seed_masked(admin_conn)
    thief = connect_app()

    def steal(request: ExtractRequest) -> CallExtraction | None:
        take_over(admin_conn, thief, seeded.job_id, "w-other")
        return None

    outcome = run_extract(app_conn, connect_app, FakeIntentExtractor([REPLY], on_call=steal))

    assert outcome.outcome is Outcome.LEASE_LOST
    assert extraction_rows(admin_conn) == []
    assert complaint_rows(admin_conn) == []
    job = job_row(admin_conn, seeded.job_id)
    assert (job["state"], job["locked_by"]) == ("running", "w-other")


def test_current_extraction_is_skipped(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], log_probe: LogProbe
) -> None:
    seeded = seed_masked(admin_conn)
    extractor = FakeIntentExtractor([REPLY])
    run_extract(app_conn, connect_app, extractor)
    before = extraction_of(admin_conn, seeded.recording_id)
    admin_conn.execute(
        "UPDATE jobs SET step = 'extract', state = 'queued', next_run_at = now() WHERE id = %s",
        (seeded.job_id,),
    )

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.OK
    assert extractor.call_count() == 1
    assert extraction_of(admin_conn, seeded.recording_id) == before  # created_at included
    assert len(complaint_rows(admin_conn)) == 1
    (entry,) = logged(log_probe, "extract.skipped_existing")
    assert entry["recording_id"] == str(seeded.recording_id)
    assert job_row(admin_conn, seeded.job_id)["step"] == "crm_sync"


@pytest.mark.parametrize(
    ("stale", "second"),
    [
        pytest.param("extractor_version", no_meeting_no_complaint(), id="old-extractor-gone"),
        pytest.param("masker_version", no_meeting_no_complaint(), id="old-masker-gone"),
        pytest.param(
            "extractor_version",
            reply(summary="Customer asks to cancel the subscription.", phrase=None),
            id="old-extractor-changed",
        ),
    ],
)
def test_stale_extraction_is_replaced(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    stale: str,
    second: CallExtraction,
) -> None:
    seeded = seed_masked(admin_conn)
    run_extract(app_conn, connect_app, FakeIntentExtractor([REPLY]))
    if stale == "extractor_version":
        admin_conn.execute("UPDATE extractions SET extractor_version = 999")
    else:
        admin_conn.execute("UPDATE transcripts SET masker_version = %s", (MASKER_VERSION - 1,))
    park_failed(admin_conn, seeded.job_id)
    (result,) = rewind(app_conn, "demo", ["call_001"], Step.EXTRACT)
    assert result.reprocessed
    extractor = FakeIntentExtractor([second])

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.OK
    assert extractor.call_count() == 1
    row = extraction_of(admin_conn, seeded.recording_id)  # exactly one row
    assert row["intent"] == _dump(second)
    assert row["extractor_version"] == EXTRACTOR_VERSION
    assert row["masker_version"] == _transcript_masker_version(admin_conn)
    assert row["has_complaint"] is second.complaint.present
    complaints = complaint_rows(admin_conn)
    if second.complaint.present:
        assert [c["summary"] for c in complaints] == [row["complaint_summary"]]
        assert row["complaint_summary"] != SUMMARY
    else:
        assert complaints == []  # the complaint that disappeared is gone
    assert job_row(admin_conn, seeded.job_id)["step"] == "crm_sync"


def test_reprocess_at_extract_does_not_call_stt_or_names(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    cli_env: str,
) -> None:
    text = "Faturam iki kez kesildi, iade istiyorum."
    prepared = prepare_transcribed(
        app_conn, admin_conn, connect_app, tmp_path, one_segment_transcript(text)
    )
    job_id = prepared.ing.jobs["call_001"]
    names = FakeNameDetector()
    assert run_mask(app_conn, connect_app, names).outcome is Outcome.OK
    names_before = names.call_count()
    extractor = FakeIntentExtractor([PermanentError("auth")])

    failed = run_extract(app_conn, connect_app, extractor)

    assert failed.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, job_id)
    assert (job["step"], job["state"], job["last_error_code"]) == ("extract", "failed", "auth")
    assert run_cli(["reprocess", "demo", "call_001"]) == EXIT_OK

    healed = run_extract(app_conn, connect_app, extractor)

    assert (healed.step, healed.outcome) == (Step.EXTRACT, Outcome.OK)
    assert job_row(admin_conn, job_id)["step"] == "crm_sync"
    assert prepared.stt.call_count() == 1
    assert names.call_count() == names_before > 0
    assert extractor.call_count() == 2  # noqa: PLR2004 - the failed call and the one after the fix


def test_each_recording_extracted_on_its_own(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    first = seed_masked(admin_conn, external_id="call_001")
    second = seed_masked(admin_conn, external_id="call_007")  # the same masked text
    answers = {first.recording_id: REPLY, second.recording_id: no_meeting_no_complaint()}

    def per_recording(request: ExtractRequest) -> CallExtraction | None:
        return answers[request.recording_id]

    extractor = FakeIntentExtractor(on_call=per_recording)

    run_extract(app_conn, connect_app, extractor)
    run_extract(app_conn, connect_app, extractor)

    assert extractor.call_count() == 2  # noqa: PLR2004 - no cache by content
    assert {call.recording_id for call in extractor.calls} == set(answers)
    assert [call.text for call in extractor.calls] == [MASKED, MASKED]
    one = extraction_of(admin_conn, first.recording_id)
    two = extraction_of(admin_conn, second.recording_id)
    assert (one["has_complaint"], two["has_complaint"]) == (True, False)
    assert one["intent"] != two["intent"]
    assert [c["recording_id"] for c in complaint_rows(admin_conn)] == [first.recording_id]


def test_extract_logs_contain_no_text(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], log_probe: LogProbe
) -> None:
    seed_masked(admin_conn, external_id="call_001")
    seed_masked(admin_conn, external_id="call_002")
    extractor = FakeIntentExtractor([REPLY, TransientError("http_503")])

    outcomes = {
        run_extract(app_conn, connect_app, extractor).outcome,
        run_extract(app_conn, connect_app, extractor).outcome,
    }

    assert outcomes == {Outcome.OK, Outcome.TRANSIENT}
    dump = log_probe.dump()
    assert log_probe.records
    assert all(len(fragment) >= MIN_FRAGMENT for fragment in LEAK_FRAGMENTS)
    assert leaked(dump, LEAK_FRAGMENTS) == []


def test_cli_worker_fake_pipeline_reaches_crm_sync(
    admin_conn: Conn, app_conn: Conn, test_database: str, tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    job_id = ing.jobs["call_001"]
    args = ["worker", "--poll-seconds", "0.05", "--audio-base-dir", str(ing.base_dir)]
    env = {"STT_PROVIDER": "fake", "LLM_PROVIDER": "fake", "TRANSCRIPT_KEY": TEST_KEY_B64}

    with spawn("voxrelay.cli", args, database=test_database, tmp_path=tmp_path, env=env) as child:
        child.wait_for_event("worker.started", START_S)
        wait_until(
            lambda: job_row(admin_conn, job_id)["state"] == "done",
            timeout_s=WAIT_S,
            what="the job to finish every step (the fake pipeline sends nothing to the CRM)",
        )
        child.send(signal.SIGTERM)

        assert child.wait_exit(EXIT_S) == EXIT_OK
        stderr = child.stderr_text()

    job = job_row(admin_conn, job_id)
    assert (job["step"], job["state"], job["last_error_code"]) == ("done", "done", None)
    row = extraction_of(admin_conn, ing.recordings["call_001"])
    assert (row["has_meeting"], row["has_complaint"]) == (False, False)
    assert SYNTHETIC_TEXT not in stderr
