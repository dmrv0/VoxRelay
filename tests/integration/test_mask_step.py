"""Task 4.2: the real `mask` step driven by the worker (fake STT, fake name detector, no network).

Every test ingests synthetic recordings, runs the real transcribe step with a fake STT and then the
real `MaskStep` with a scripted `FakeNameDetector`. Transcripts are fictional (`tests.mask_data`).
"""

import json
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.cli_util import run_cli
from tests.integration.mask_fixtures import (
    entity_rows,
    one_segment_transcript,
    prepare_transcribed,
    run_mask,
    synth_transcript,
    transcript_row,
)
from tests.integration.probes import LogProbe, leaked
from tests.integration.proc_util import spawn
from tests.integration.queue_fixtures import (
    job_events,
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
    MARKER,
    TEST_KEY,
    TEST_KEY_B64,
    default_wav,
    ingest_files,
    make_transcript,
    run_registry,
)
from tests.mask_data import (
    EXPECTED_ENTITIES,
    MASKED_SEG1,
    MASKED_SEG2,
    NEEDLES,
    SYNTH,
    SYNTH_MASKED,
)
from voxrelay.crypto import TranscriptCipher
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.llm.model import NameRequest
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import mask_source
from voxrelay.queue.errors import PermanentError, RateLimitedError, StepError, TransientError
from voxrelay.queue.model import Outcome, Step
from voxrelay.steps.mask import MaskStep
from voxrelay.stt.clean import source_text
from voxrelay.stt.fake import SYNTHETIC_TEXT
from voxrelay.stt.model import Segment, Transcript

pytestmark = pytest.mark.db

EXIT_OK = 0
WAIT_S = 15.0
START_S = 10.0
EXIT_S = 10.0
RATE_LIMIT_HINT_S = 30.0
SPLIT_S = 1.5
AUDIO_S = 3.0
NUMBER_NEEDLES = (
    "10000000146",
    "0532 123 45 67",
    "05321234567",
    "zeynep.kaya@example.com",
    "4111 1111 1111 1111",
    "TR33",
    "6457 8413",
)
NAMES = ("Zeynep Kaya",)
CHUNK_CHARS = 50
LONG_TEXT = "Lale" + " dosya" * 31 + " okey" + " Lale"
SYNTH_FRAGMENTS = tuple(SYNTH[i : i + 8] for i in range(len(SYNTH) - 7))


def _entities_as_tuples(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (r["type"], r["detector"], r["raw_start"], r["raw_end"], r["masked_start"], r["masked_end"])
        for r in rows
    ]


def test_constants_fit_the_fixture() -> None:
    assert len(LONG_TEXT) == 200  # noqa: PLR2004
    assert SPLIT_S < AUDIO_S


def test_mask_stores_masked_text_and_entities(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    recording = prepared.ing.recordings["call_001"]
    detector = FakeNameDetector([NAMES])

    outcome = run_mask(app_conn, connect_app, detector)

    assert outcome.outcome is Outcome.OK
    job = job_row(admin_conn, prepared.ing.jobs["call_001"])
    assert (job["step"], job["state"]) == ("extract", "queued")
    row = transcript_row(admin_conn, recording)
    assert row["masked_text"] == SYNTH_MASKED
    assert row["masked_at"] is not None
    assert row["segments_masked"] == [
        {"start_s": 0.0, "end_s": SPLIT_S, "text": MASKED_SEG1},
        {"start_s": SPLIT_S, "end_s": AUDIO_S, "text": MASKED_SEG2},
    ]
    rows = entity_rows(admin_conn)
    assert [(r["type"], r["detector"]) for r in rows] == list(EXPECTED_ENTITIES)
    expected = mask_source(source_text(synth_transcript(), language="tr"), NAMES, pack=TURKISH)
    assert _entities_as_tuples(rows) == [
        (e.type.value, e.detector.value, e.raw_start, e.raw_end, e.masked_start, e.masked_end)
        for e in expected.entities
    ]
    assert {r["recording_id"] for r in rows} == {recording}
    assert {r["tenant_id"] for r in rows} == {"demo"}


def test_masked_outputs_hold_no_fixture_pii(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    run_mask(app_conn, connect_app, FakeNameDetector([NAMES]))
    job_id = prepared.ing.jobs["call_001"]

    stored = {
        "masked_text": scalar(admin_conn, "SELECT masked_text FROM transcripts"),
        "segments_masked": scalar(admin_conn, "SELECT segments_masked::text FROM transcripts"),
        "entities": "\n".join(
            str(v) for v in admin_conn.execute("SELECT row_to_json(e)::text FROM pii_entities e")
        ),
        "job": job_json(admin_conn, job_id),
        "events": json.dumps(job_events(admin_conn, job_id), default=str),
    }

    for where, text in stored.items():
        assert leaked(text, NEEDLES) == [], where
    assert stored["entities"]


def test_mask_logs_contain_no_pii(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    log_probe: LogProbe,
) -> None:
    prepare_transcribed(
        app_conn,
        admin_conn,
        connect_app,
        tmp_path,
        synth_transcript(),
        external_ids=("call_001", "call_002"),
    )
    detector = FakeNameDetector([NAMES, TransientError("http_503")])

    first = run_mask(app_conn, connect_app, detector)
    second = run_mask(app_conn, connect_app, detector)

    assert {first.outcome, second.outcome} == {Outcome.OK, Outcome.TRANSIENT}
    dump = log_probe.dump()
    assert log_probe.records
    assert leaked(dump, NEEDLES) == []
    assert leaked(dump, SYNTH_FRAGMENTS) == []


def test_name_detector_sees_premasked_text_only(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    seen: list[str] = []

    def record(request: NameRequest) -> tuple[str, ...] | None:
        seen.append(request.text)
        return None

    outcome = run_mask(app_conn, connect_app, FakeNameDetector(on_call=record))

    assert outcome.outcome is Outcome.OK
    assert seen
    joined = " ".join(seen)
    for token in ("[TCKN]", "[PHONE]", "[EMAIL]", "[IBAN]", "[CARD]"):
        assert token in joined
    assert leaked(joined, NUMBER_NEEDLES) == []


def test_no_transaction_open_during_llm_call(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    seen: dict[str, Any] = {}

    def inspect_connection(request: NameRequest) -> tuple[str, ...] | None:
        seen["status"] = app_conn.info.transaction_status
        seen["state"] = scalar(
            admin_conn,
            "SELECT state FROM pg_stat_activity WHERE pid = %s",
            (app_conn.info.backend_pid,),
        )
        return None

    outcome = run_mask(app_conn, connect_app, FakeNameDetector(on_call=inspect_connection))

    assert outcome.outcome is Outcome.OK
    assert seen["status"].name == "IDLE"
    assert seen["state"] == "idle"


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
        pytest.param(PermanentError("auth"), Outcome.PERMANENT, "failed", 1, 0, "auth", id="auth"),
    ],
)
def test_llm_failure_never_stores_unmasked(  # noqa: PLR0913, PLR0917 - one per column
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    error: StepError,
    outcome: Outcome,
    state: str,
    attempts: int,
    waits: int,
    code: str,
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    job_id = prepared.ing.jobs["call_001"]

    result = run_mask(app_conn, connect_app, FakeNameDetector([error]))

    assert result.outcome is outcome
    job = job_row(admin_conn, job_id)
    assert (job["step"], job["state"]) == ("mask", state)
    assert (job["attempts"], job["rate_limited_waits"]) == (attempts, waits)
    assert job["last_error_code"] == code
    if outcome is Outcome.RATE_LIMITED:
        assert seconds_from_now(admin_conn, job_id, "next_run_at") >= RATE_LIMIT_HINT_S - 1
    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert row["masked_text"] is None
    assert row["segments_masked"] is None
    assert entity_rows(admin_conn) == []


def test_reprocess_after_mask_failure_does_not_call_stt(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    cli_env: str,
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    job_id = prepared.ing.jobs["call_001"]
    detector = FakeNameDetector([PermanentError("auth")])

    failed = run_mask(app_conn, connect_app, detector)

    assert failed.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, job_id)
    assert (job["step"], job["state"], job["last_error_code"]) == ("mask", "failed", "auth")
    assert run_cli(["reprocess", "demo", "call_001"]) == EXIT_OK

    healed = run_mask(app_conn, connect_app, detector)

    assert (healed.step, healed.outcome) == (Step.MASK, Outcome.OK)
    assert job_row(admin_conn, job_id)["step"] == "extract"
    assert prepared.stt.call_count() == 1
    assert detector.call_count() == 2  # noqa: PLR2004 - the failed call and the one after the fix


def test_stored_mask_is_never_recomputed(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    log_probe: LogProbe,
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    recording = prepared.ing.recordings["call_001"]
    detector = FakeNameDetector([NAMES])
    run_mask(app_conn, connect_app, detector)
    before = transcript_row(admin_conn, recording)
    entities_before = entity_rows(admin_conn)
    admin_conn.execute(
        "UPDATE jobs SET step = 'mask', state = 'queued', next_run_at = now() WHERE id = %s",
        (prepared.ing.jobs["call_001"],),
    )

    outcome = run_mask(app_conn, connect_app, detector)

    assert outcome.outcome is Outcome.OK
    assert detector.call_count() == 1
    after = transcript_row(admin_conn, recording)
    for name in ("masked_text", "masked_at", "segments_masked", "raw_ciphertext"):
        assert after[name] == before[name]
    assert entity_rows(admin_conn) == entities_before
    (entry,) = logged(log_probe, "mask.skipped_existing")
    assert entry["recording_id"] == str(recording)
    assert job_row(admin_conn, prepared.ing.jobs["call_001"])["step"] == "extract"


def test_each_recording_is_masked_on_its_own(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    text = "Dosyayı Lale'ye ilettim."
    prepared = prepare_transcribed(
        app_conn,
        admin_conn,
        connect_app,
        tmp_path,
        one_segment_transcript(text),
        external_ids=("call_001", "call_007"),
    )
    first_id = prepared.ing.recordings["call_001"]

    def only_for_first(request: NameRequest) -> tuple[str, ...] | None:
        return ("Lale",) if request.recording_id == first_id else None

    detector = FakeNameDetector(on_call=only_for_first)

    run_mask(app_conn, connect_app, detector)
    run_mask(app_conn, connect_app, detector)

    assert transcript_row(admin_conn, first_id)["masked_text"] == "Dosyayı [NAME]'ye ilettim."
    second = transcript_row(admin_conn, prepared.ing.recordings["call_007"])
    assert second["masked_text"] == text
    assert detector.call_count() == 2  # noqa: PLR2004
    assert {call.recording_id for call in detector.calls} == set(prepared.ing.recordings.values())


def test_hallucination_segments_are_dropped(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    transcript = Transcript(
        text="Altyazı M.K. Merhaba.",
        segments=(
            Segment(start_s=0.0, end_s=1.0, text="Altyazı M.K."),
            Segment(start_s=1.0, end_s=2.0, text="Merhaba."),
        ),
        language="tr",
        duration_s=AUDIO_S,
    )
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, transcript)

    run_mask(app_conn, connect_app, FakeNameDetector())

    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert row["masked_text"] == "Merhaba."
    assert row["segments_masked"] == [{"start_s": 1.0, "end_s": 2.0, "text": "Merhaba."}]


def test_empty_transcript_masks_to_empty_without_llm(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, make_transcript(""))
    detector = FakeNameDetector()

    outcome = run_mask(app_conn, connect_app, detector)

    assert outcome.outcome is Outcome.OK
    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert (row["masked_text"], row["segments_masked"]) == ("", [])
    assert entity_rows(admin_conn) == []
    assert detector.call_count() == 0
    assert job_row(admin_conn, prepared.ing.jobs["call_001"])["step"] == "extract"


def test_long_transcript_is_chunked(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(
        app_conn, admin_conn, connect_app, tmp_path, one_segment_transcript(LONG_TEXT)
    )
    texts: list[str] = []

    def only_the_last_chunk_names_lale(request: NameRequest) -> tuple[str, ...] | None:
        texts.append(request.text)
        return ("Lale",) if request.text.endswith("Lale") else None

    detector = FakeNameDetector(on_call=only_the_last_chunk_names_lale)

    outcome = run_mask(app_conn, connect_app, detector, max_chunk_chars=CHUNK_CHARS)

    assert outcome.outcome is Outcome.OK
    assert len(texts) >= 4  # noqa: PLR2004
    assert all(len(text) <= CHUNK_CHARS for text in texts)
    assert texts[0].startswith("Lale")  # the name is in the first chunk too, but not reported there
    assert [text.endswith("Lale") for text in texts].count(True) == 1
    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert row["masked_text"] == "[NAME]" + " dosya" * 31 + " okey [NAME]"
    assert "Lale" not in row["masked_text"]
    assert [r["raw_start"] for r in entity_rows(admin_conn)] == [0, len(LONG_TEXT) - 4]


def test_transcript_missing_is_permanent(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    job = seed_jobs(admin_conn, 1, step="mask")[0]
    detector = FakeNameDetector()

    outcome = run_mask(app_conn, connect_app, detector)

    assert outcome.outcome is Outcome.PERMANENT
    row = job_row(admin_conn, job.job_id)
    assert (row["step"], row["state"]) == ("mask", "failed")
    assert (row["last_error_class"], row["last_error_code"]) == ("permanent", "transcript_missing")
    assert row["last_error_message"] == "transcript row not found"
    assert detector.call_count() == 0


@pytest.mark.parametrize(
    ("key_id", "key", "code"),
    [
        pytest.param("k1", bytes(32), "decrypt_failed", id="wrong-key"),
        pytest.param("k2", TEST_KEY, "unknown_key_id", id="unknown-key-id"),
    ],
)
def test_wrong_key_is_permanent(  # noqa: PLR0913, PLR0917 - one per column
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    key_id: str,
    key: bytes,
    code: str,
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    detector = FakeNameDetector()
    step = MaskStep(detector, TranscriptCipher(key_id, key))

    outcome = run_registry(app_conn, connect_app, {Step.MASK: step})

    assert outcome.outcome is Outcome.PERMANENT
    row = job_row(admin_conn, prepared.ing.jobs["call_001"])
    assert (row["step"], row["state"], row["last_error_code"]) == ("mask", "failed", code)
    assert row["last_error_message"] == "transcript cannot be decrypted"
    assert detector.call_count() == 0
    assert transcript_row(admin_conn, prepared.ing.recordings["call_001"])["masked_text"] is None


def test_lease_lost_during_llm_stores_nothing(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    job_id = prepared.ing.jobs["call_001"]
    thief = connect_app()

    def steal(request: NameRequest) -> tuple[str, ...] | None:
        take_over(admin_conn, thief, job_id, "w-other")
        return None

    outcome = run_mask(app_conn, connect_app, FakeNameDetector(on_call=steal))

    assert outcome.outcome is Outcome.LEASE_LOST
    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert row["masked_text"] is None
    assert entity_rows(admin_conn) == []
    job = job_row(admin_conn, job_id)
    assert (job["state"], job["locked_by"]) == ("running", "w-other")


def test_raw_transcript_stays_encrypted_after_masking(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    """The raw transcript stays encrypted; the plaintext is never written back to the table."""
    prepared = prepare_transcribed(app_conn, admin_conn, connect_app, tmp_path, synth_transcript())
    run_mask(app_conn, connect_app, FakeNameDetector([NAMES]))

    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])

    for needle in NEEDLES:
        assert needle.encode() not in bytes(row["raw_ciphertext"])
    assert prepared.stt.call_count() == 1


def _worker_env(llm_provider: str) -> dict[str, str]:
    return {
        "STT_PROVIDER": "fake",
        "LLM_PROVIDER": llm_provider,
        "GROQ_API_KEY": "",
        "TRANSCRIPT_KEY": TEST_KEY_B64,
    }


def test_cli_worker_with_fake_stt_and_fake_llm(
    admin_conn: Conn, app_conn: Conn, test_database: str, tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    job_id = ing.jobs["call_001"]
    args = ["worker", "--poll-seconds", "0.05", "--audio-base-dir", str(ing.base_dir)]

    with spawn(
        "voxrelay.cli", args, database=test_database, tmp_path=tmp_path, env=_worker_env("fake")
    ) as child:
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
    row = transcript_row(admin_conn, ing.recordings["call_001"])
    assert row["masked_text"] == SYNTHETIC_TEXT  # it holds no PII, so masking leaves it as is
    assert SYNTHETIC_TEXT not in stderr


def test_cli_worker_without_llm_key_fails_mask_as_auth(
    admin_conn: Conn, app_conn: Conn, test_database: str, tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    job_id = ing.jobs["call_001"]
    args = ["worker", "--poll-seconds", "0.05", "--audio-base-dir", str(ing.base_dir)]

    with spawn(
        "voxrelay.cli", args, database=test_database, tmp_path=tmp_path, env=_worker_env("")
    ) as child:
        child.wait_for_event("worker.started", START_S)
        wait_until(
            lambda: job_row(admin_conn, job_id)["state"] == "failed",
            timeout_s=WAIT_S,
            what="the job to fail at mask",
        )
        child.send(signal.SIGTERM)

        assert child.wait_exit(EXIT_S) == EXIT_OK

    job = job_row(admin_conn, job_id)
    assert (job["step"], job["last_error_class"], job["last_error_code"]) == (
        "mask",
        "permanent",
        "auth",
    )
    row = transcript_row(admin_conn, ing.recordings["call_001"])
    assert row["masked_text"] is None
    assert entity_rows(admin_conn) == []


def test_marker_text_survives_masking_untouched(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared = prepare_transcribed(
        app_conn, admin_conn, connect_app, tmp_path, make_transcript(MARKER)
    )

    run_mask(app_conn, connect_app, FakeNameDetector())

    row = transcript_row(admin_conn, prepared.ing.recordings["call_001"])
    assert row["masked_text"] == MARKER
    assert row["segments_masked"] == [{"start_s": 0.0, "end_s": AUDIO_S, "text": MARKER}]
    assert entity_rows(admin_conn) == []
