"""Task 3.1: the real `transcribe` step, driven by the worker against a fake STT (no network).

Every test ingests a tmp manifest whose files are synthetic silence, runs one or two `run_once`
passes with a registry that holds the transcribe step, and reads the result back as an admin.
"""

import signal
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from tests.cli_util import run_cli
from tests.fakes.steps import FakeSteps
from tests.fakes.wav import chunk, fmt_payload, riff, wav_bytes
from tests.integration.probes import LogProbe, leaked
from tests.integration.proc_util import spawn
from tests.integration.queue_fixtures import (
    job_json,
    job_row,
    logged,
    seconds_from_now,
    take_over,
    wait_until,
)
from tests.integration.sqlutil import Conn, scalar
from tests.integration.transcribe_fixtures import (
    MARKER,
    TEST_KEY_B64,
    Ingested,
    audio_path,
    default_wav,
    fixed_cipher,
    ingest_files,
    insert_transcript,
    make_transcript,
    run_registry,
    run_transcribe,
    transcribe_step,
    transcript_rows,
)
from voxrelay.crypto import CryptoError, Sealed, transcript_aad
from voxrelay.queue.errors import (
    PermanentError,
    RateLimitedError,
    StepError,
    TransientError,
    classify_http_status,
)
from voxrelay.queue.model import Lease, Outcome, Step
from voxrelay.steps.base import Registry, StepContext
from voxrelay.steps.transcribe import TranscribeStep
from voxrelay.stt.audio import ISSUE_MESSAGES, AudioIssue
from voxrelay.stt.fake import SYNTHETIC_TEXT, FakeSTT
from voxrelay.stt.model import SttRequest, Transcript, transcript_from_bytes

pytestmark = pytest.mark.db

EXIT_OK = 0
EXIT_FAILED = 1
WAIT_S = 15.0
START_S = 10.0
EXIT_S = 10.0
RATE_LIMIT_HINT_S = 30.0
THREE_SECONDS = 3.0
TRUNCATED_WAV = wav_bytes(declared_data_bytes=5_073_920, total_bytes=2_048)


def _open(row: dict[str, Any]) -> Transcript:
    """Decrypt a transcripts row the way Phase 4 will."""
    sealed = Sealed(row["key_id"], bytes(row["raw_nonce"]), bytes(row["raw_ciphertext"]))
    aad = transcript_aad(row["tenant_id"], row["recording_id"])
    return transcript_from_bytes(fixed_cipher().open(sealed, aad))


def test_transcribe_stores_encrypted_transcript_and_advances(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    wav = wav_bytes(seconds=3.0)
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": wav})
    stt = FakeSTT([make_transcript(MARKER)])

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert outcome.outcome is Outcome.OK
    job = job_row(admin_conn, ing.jobs["call_001"])
    assert (job["step"], job["state"]) == ("mask", "queued")
    (row,) = transcript_rows(admin_conn)
    assert (row["tenant_id"], row["recording_id"]) == ("demo", ing.recordings["call_001"])
    assert (row["provider"], row["model"], row["language"]) == ("fake", "fake-stt-1", "tr")
    assert row["duration_s"] == THREE_SECONDS
    assert row["key_id"] == "k1"
    assert row["masked_text"] is None
    (call,) = stt.calls
    assert (call.audio, call.duration_s, call.language) == (wav, 3.0, "tr")
    assert call.recording_id == ing.recordings["call_001"]


def test_duration_comes_from_the_wav_header_not_the_provider(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    stt = FakeSTT([make_transcript(MARKER, duration_s=99.0)])

    run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    (row,) = transcript_rows(admin_conn)
    assert row["duration_s"] == THREE_SECONDS


def test_empty_transcript_is_stored_and_the_step_succeeds(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    empty = make_transcript("")

    outcome = run_transcribe(app_conn, connect_app, FakeSTT([empty]), ing.base_dir)

    assert outcome.outcome is Outcome.OK
    (row,) = transcript_rows(admin_conn)
    assert _open(row) == empty
    assert job_row(admin_conn, ing.jobs["call_001"])["step"] == "mask"


def test_raw_transcript_encrypted(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(
        app_conn, admin_conn, tmp_path, {"call_001": default_wav(), "call_002": default_wav()}
    )
    scripted = make_transcript(MARKER)
    run_transcribe(app_conn, connect_app, FakeSTT([scripted]), ing.base_dir)

    (row,) = transcript_rows(admin_conn)

    assert MARKER.encode() not in bytes(row["raw_ciphertext"])
    as_json = scalar(admin_conn, "SELECT row_to_json(t)::text FROM transcripts AS t")
    assert MARKER not in as_json
    assert _open(row) == scripted
    other = next(rid for name, rid in ing.recordings.items() if rid != row["recording_id"])
    sealed = Sealed(row["key_id"], bytes(row["raw_nonce"]), bytes(row["raw_ciphertext"]))
    with pytest.raises(CryptoError):
        fixed_cipher().open(sealed, transcript_aad("demo", other))


def test_transcribe_logs_contain_no_transcript_text(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    log_probe: LogProbe,
) -> None:
    ing = ingest_files(
        app_conn, admin_conn, tmp_path, {"call_001": default_wav(), "call_002": default_wav()}
    )
    stt = FakeSTT([make_transcript(MARKER), TransientError("http_503")])

    first = run_transcribe(app_conn, connect_app, stt, ing.base_dir)
    second = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert {first.outcome, second.outcome} == {Outcome.OK, Outcome.TRANSIENT}
    assert log_probe.records
    assert leaked(log_probe.dump(), [MARKER]) == []
    for job_id in ing.jobs.values():
        assert leaked(job_json(admin_conn, job_id), [MARKER]) == []
    assert (
        leaked(scalar(admin_conn, "SELECT row_to_json(t)::text FROM transcripts AS t"), [MARKER])
        == []
    )


def test_truncated_audio_fails_permanently(  # noqa: PLR0913, PLR0917 - fixtures
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    cli_env: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_005": TRUNCATED_WAV})
    stt = FakeSTT()

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, ing.jobs["call_005"])
    assert (job["step"], job["state"]) == ("transcribe", "failed")
    assert (job["last_error_class"], job["last_error_code"]) == ("permanent", "audio_truncated")
    assert job["attempts"] == 1
    assert job["last_error_message"] == "declared audio exceeds file size"
    assert stt.call_count() == 0
    assert transcript_rows(admin_conn) == []
    capsys.readouterr()
    assert run_cli(["status", "demo"]) == EXIT_OK
    tokens = capsys.readouterr().out.splitlines()[1].split()
    assert tokens == "call_005 transcribe failed 1 0 permanent:audio_truncated - -".split()


def _missing(app: Conn, admin: Conn, tmp: Path) -> Ingested:
    return ingest_files(app, admin, tmp, {"call_001": None})


def _appeared_later(app: Conn, admin: Conn, tmp: Path) -> Ingested:
    ing = _missing(app, admin, tmp)
    path = audio_path(ing.base_dir, "call_001")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(default_wav())
    return ing


def _rewritten(app: Conn, admin: Conn, tmp: Path, edit: Callable[[bytes], bytes]) -> Ingested:
    original = default_wav()
    ing = ingest_files(app, admin, tmp, {"call_001": original})
    audio_path(ing.base_dir, "call_001").write_bytes(edit(original))
    return ing


def _same_size_other_bytes(app: Conn, admin: Conn, tmp: Path) -> Ingested:
    return _rewritten(app, admin, tmp, lambda data: data[:-1] + b"\x07")


def _appended(app: Conn, admin: Conn, tmp: Path) -> Ingested:
    return _rewritten(app, admin, tmp, lambda data: data + b"\x00")


def _symlinked(app: Conn, admin: Conn, tmp: Path) -> Ingested:
    ing = ingest_files(app, admin, tmp, {"call_001": default_wav()})
    outside = tmp / "outside.wav"
    outside.write_bytes(default_wav())
    path = audio_path(ing.base_dir, "call_001")
    path.unlink()
    path.symlink_to(outside)
    return ing


def _now_a_directory(app: Conn, admin: Conn, tmp: Path) -> Ingested:
    ing = ingest_files(app, admin, tmp, {"call_001": default_wav()})
    path = audio_path(ing.base_dir, "call_001")
    path.unlink()
    path.mkdir()
    return ing


def _plain(data: bytes) -> Callable[[Conn, Conn, Path], Ingested]:
    return lambda app, admin, tmp: ingest_files(app, admin, tmp, {"call_001": data})


NO_FMT_OR_DATA = riff(chunk(b"fmt ", fmt_payload()))
PREFLIGHT_CASES = [
    pytest.param(_missing, "audio_missing", None, id="no-file-at-ingest"),
    pytest.param(_appeared_later, "audio_missing", None, id="file-appeared-after-ingest"),
    pytest.param(_same_size_other_bytes, "audio_changed", None, id="same-size-other-bytes"),
    pytest.param(_appended, "audio_changed", None, id="bytes-appended"),
    pytest.param(_symlinked, "audio_unsafe_path", None, id="symlink-after-ingest"),
    pytest.param(_now_a_directory, "audio_missing", None, id="directory-after-ingest"),
    pytest.param(
        _plain(wav_bytes(seconds=0.125)), "audio_too_large", 1_000, id="above-upload-limit"
    ),
    pytest.param(_plain(b"ID3" + bytes(100)), "audio_unsupported", None, id="not-a-wav"),
    pytest.param(_plain(NO_FMT_OR_DATA), "audio_invalid", None, id="no-data-chunk"),
    pytest.param(_plain(wav_bytes(seconds=0.0)), "audio_empty", None, id="empty-data"),
]


@pytest.mark.parametrize(("setup", "code", "limit"), PREFLIGHT_CASES)
def test_audio_preflight_failures_are_permanent(  # noqa: PLR0913, PLR0917 - params
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    setup: Callable[[Conn, Conn, Path], Ingested],
    code: str,
    limit: int | None,
) -> None:
    ing = setup(app_conn, admin_conn, tmp_path)
    stt = FakeSTT()
    cap: dict[str, Any] = {} if limit is None else {"max_audio_bytes": limit}

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir, **cap)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, ing.jobs["call_001"])
    assert (job["step"], job["state"]) == ("transcribe", "failed")
    assert (job["last_error_class"], job["last_error_code"]) == ("permanent", code)
    assert job["last_error_message"] == ISSUE_MESSAGES[AudioIssue(code)]
    assert str(tmp_path) not in job_json(admin_conn, ing.jobs["call_001"])
    assert stt.call_count() == 0
    assert transcript_rows(admin_conn) == []


def test_audio_at_exactly_the_upload_limit_is_accepted(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    wav = wav_bytes(seconds=0.125)
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": wav})

    outcome = run_transcribe(
        app_conn, connect_app, FakeSTT(), ing.base_dir, max_audio_bytes=len(wav)
    )

    assert outcome.outcome is Outcome.OK


def test_stt_auth_failure_then_reprocess(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    cli_env: str,
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    unauthorized = StepError(classify_http_status(401, None, datetime.now(UTC)))
    stt = FakeSTT([unauthorized])

    first = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert first.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, ing.jobs["call_001"])
    assert (job["state"], job["step"]) == ("failed", "transcribe")
    assert (job["last_error_class"], job["last_error_code"]) == ("permanent", "auth")
    assert job["last_error_message"] == "http status=401"
    assert run_cli(["reprocess", "demo", "call_001"]) == EXIT_OK

    second = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert second.outcome is Outcome.OK
    assert len(transcript_rows(admin_conn)) == 1
    assert stt.call_count() == 2  # noqa: PLR2004 - the failed call and the one after the fix


@pytest.mark.parametrize(
    ("error", "outcome", "attempts", "waits"),
    [
        pytest.param(TransientError("http_503"), Outcome.TRANSIENT, 1, 0, id="transient"),
        pytest.param(
            RateLimitedError("http_429", retry_after_s=RATE_LIMIT_HINT_S),
            Outcome.RATE_LIMITED,
            0,
            1,
            id="rate-limited",
        ),
    ],
)
def test_stt_transient_and_rate_limited(  # noqa: PLR0913, PLR0917 - one per column
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    error: StepError,
    outcome: Outcome,
    attempts: int,
    waits: int,
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    job_id = ing.jobs["call_001"]

    result = run_transcribe(app_conn, connect_app, FakeSTT([error]), ing.base_dir)

    assert result.outcome is outcome
    job = job_row(admin_conn, job_id)
    assert (job["state"], job["step"]) == ("retry_wait", "transcribe")
    assert (job["attempts"], job["rate_limited_waits"]) == (attempts, waits)
    if outcome is Outcome.RATE_LIMITED:
        assert seconds_from_now(admin_conn, job_id, "next_run_at") >= RATE_LIMIT_HINT_S - 1
    assert transcript_rows(admin_conn) == []


def test_stored_transcript_is_never_retranscribed(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    log_probe: LogProbe,
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    stt = FakeSTT()
    run_transcribe(app_conn, connect_app, stt, ing.base_dir)
    (before,) = transcript_rows(admin_conn)
    admin_conn.execute(
        "UPDATE jobs SET step = 'transcribe', state = 'queued', next_run_at = now() WHERE id = %s",
        (ing.jobs["call_001"],),
    )
    audio_path(ing.base_dir, "call_001").unlink()  # a re-read would now fail as audio_missing

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert outcome.outcome is Outcome.OK
    assert job_row(admin_conn, ing.jobs["call_001"])["step"] == "mask"
    assert stt.call_count() == 1
    (after,) = transcript_rows(admin_conn)
    for column in ("raw_ciphertext", "raw_nonce", "created_at"):
        assert after[column] == before[column]
    (entry,) = logged(log_probe, "transcribe.skipped_existing")
    assert entry["recording_id"] == str(ing.recordings["call_001"])


def test_concurrent_insert_conflict_surfaces_and_the_retry_skips(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    recording = ing.recordings["call_001"]
    stt = FakeSTT(on_call=lambda request: insert_transcript(admin_conn, "demo", recording))

    first = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert first.outcome is Outcome.TRANSIENT
    job = job_row(admin_conn, ing.jobs["call_001"])
    assert (job["step"], job["state"]) == ("transcribe", "retry_wait")
    assert job["last_error_code"] == "unexpected_error"
    assert job["last_error_message"] == "UniqueViolation"
    second = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert second.outcome is Outcome.OK
    assert job_row(admin_conn, ing.jobs["call_001"])["step"] == "mask"
    assert stt.call_count() == 1
    assert len(transcript_rows(admin_conn)) == 1


def test_reprocess_after_mask_failure_does_not_call_stt(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    cli_env: str,
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    stt = FakeSTT()
    steps = FakeSteps()
    steps.fail(Step.MASK, PermanentError("http_422"))
    registry: Registry = {
        Step.TRANSCRIBE: transcribe_step(stt, ing.base_dir),
        Step.MASK: steps.registry()[Step.MASK],
    }
    assert run_registry(app_conn, connect_app, registry).outcome is Outcome.OK

    failed = run_registry(app_conn, connect_app, registry)

    assert failed.outcome is Outcome.PERMANENT
    assert job_row(admin_conn, ing.jobs["call_001"])["step"] == "mask"
    steps.fix(Step.MASK)
    assert run_cli(["reprocess", "demo", "call_001"]) == EXIT_OK

    healed = run_registry(app_conn, connect_app, registry)

    assert (healed.step, healed.outcome) == (Step.MASK, Outcome.OK)
    assert stt.call_count() == 1
    assert steps.count_step(Step.MASK) == 2  # noqa: PLR2004 - failed once, then fixed


def test_identical_audio_is_transcribed_per_recording(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    wav = default_wav()
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": wav, "call_007": wav})
    stt = FakeSTT()

    run_transcribe(app_conn, connect_app, stt, ing.base_dir)
    run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert stt.call_count() == 2  # noqa: PLR2004 - one call per recording, no reuse
    assert {call.recording_id for call in stt.calls} == set(ing.recordings.values())
    rows = transcript_rows(admin_conn)
    assert len(rows) == 2  # noqa: PLR2004
    assert rows[0]["raw_nonce"] != rows[1]["raw_nonce"]
    assert rows[0]["raw_ciphertext"] != rows[1]["raw_ciphertext"]
    for row in rows:
        assert _open(row).text == SYNTHETIC_TEXT
        wrong = next(rid for rid in ing.recordings.values() if rid != row["recording_id"])
        sealed = Sealed(row["key_id"], bytes(row["raw_nonce"]), bytes(row["raw_ciphertext"]))
        with pytest.raises(CryptoError):
            fixed_cipher().open(sealed, transcript_aad("demo", wrong))


def test_no_transaction_open_during_stt_call(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    seen: dict[str, Any] = {}

    def inspect_connection(request: SttRequest) -> None:
        seen["status"] = app_conn.info.transaction_status
        seen["state"] = scalar(
            admin_conn,
            "SELECT state FROM pg_stat_activity WHERE pid = %s",
            (app_conn.info.backend_pid,),
        )

    stt = FakeSTT(on_call=inspect_connection)

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert outcome.outcome is Outcome.OK
    assert seen["status"].name == "IDLE"
    assert seen["state"] == "idle"


def test_lease_lost_during_stt_stores_nothing(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    job_id = ing.jobs["call_001"]
    thief = connect_app()

    def steal(request: SttRequest) -> None:
        take_over(admin_conn, thief, job_id, "w-other")

    outcome = run_transcribe(app_conn, connect_app, FakeSTT(on_call=steal), ing.base_dir)

    assert outcome.outcome is Outcome.LEASE_LOST
    assert transcript_rows(admin_conn) == []
    job = job_row(admin_conn, job_id)
    assert (job["state"], job["locked_by"]) == ("running", "w-other")


def test_recording_missing_is_permanent(app_conn: Conn, tmp_path: Path) -> None:
    lease = Lease(
        job_id=uuid4(),
        tenant_id="demo",
        recording_id=UUID(int=404),
        step=Step.TRANSCRIBE,
        attempt=1,
        rate_limited_waits=0,
        token=uuid4(),
        until=datetime.now(UTC) + timedelta(hours=1),
        worker_id="w-t",
    )
    stt = FakeSTT()
    step = TranscribeStep(stt, fixed_cipher(), tmp_path)

    with pytest.raises(PermanentError) as excinfo:
        step(StepContext(lease, app_conn, lambda: None))

    assert excinfo.value.error.code == "recording_missing"
    assert stt.call_count() == 0


def _worker_env(key: str) -> dict[str, str]:
    return {"STT_PROVIDER": "fake", "LLM_PROVIDER": "fake", "TRANSCRIPT_KEY": key}


def test_cli_worker_with_fake_stt(
    admin_conn: Conn, app_conn: Conn, test_database: str, tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    job_id = ing.jobs["call_001"]
    args = ["worker", "--poll-seconds", "0.05", "--audio-base-dir", str(ing.base_dir)]

    with spawn(
        "voxrelay.cli",
        args,
        database=test_database,
        tmp_path=tmp_path,
        env=_worker_env(TEST_KEY_B64),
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
    assert len(transcript_rows(admin_conn)) == 1
    assert SYNTHETIC_TEXT not in stderr


def test_cli_worker_without_transcript_key_exits_before_starting(
    test_database: str, tmp_path: Path
) -> None:
    with spawn(
        "voxrelay.cli",
        ["worker", "--poll-seconds", "0.05", "--audio-base-dir", str(tmp_path)],
        database=test_database,
        tmp_path=tmp_path,
        env=_worker_env(""),
    ) as child:
        assert child.wait_exit(EXIT_S) == EXIT_FAILED

        assert child.count_event("worker.started") == 0
        assert child.count_event("cli.failed") == 1
