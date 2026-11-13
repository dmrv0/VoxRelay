"""Task 3.2: `TranscribeStep` with a real `GroqSTT` over `httpx.MockTransport` (no network)."""

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from tests.cli_util import run_cli
from tests.fakes.groq_http import KEY, Recorder, multipart_parts, verbose_json
from tests.integration.probes import LogProbe, leaked
from tests.integration.queue_fixtures import job_json, job_row, logged, seconds_from_now
from tests.integration.sqlutil import Conn, scalar
from tests.integration.transcribe_fixtures import (
    MARKER,
    default_wav,
    ingest_files,
    run_transcribe,
    transcript_rows,
)
from voxrelay.queue.model import Outcome
from voxrelay.stt.groq import GroqSTT

pytestmark = pytest.mark.db

EXIT_OK = 0
RECORDINGS = 3
HINT_S = 12


def _stt(recorder: Recorder) -> GroqSTT:
    return GroqSTT(SecretStr(KEY), transport=recorder.transport())


def test_groq_step_stores_transcript(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    wav = default_wav()
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": wav})
    recorder = Recorder(default=verbose_json(MARKER))

    outcome = run_transcribe(app_conn, connect_app, _stt(recorder), ing.base_dir)

    assert outcome.outcome is Outcome.OK
    (row,) = transcript_rows(admin_conn)
    assert (row["provider"], row["model"]) == ("groq", "whisper-large-v3")
    (sent,) = recorder.requests
    assert multipart_parts(sent)["file"].value == wav
    assert job_row(admin_conn, ing.jobs["call_001"])["step"] == "mask"


def test_broken_key_then_reprocess(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    cli_env: str,
) -> None:
    files = {f"call_00{n}": default_wav() for n in range(1, RECORDINGS + 1)}
    ing = ingest_files(app_conn, admin_conn, tmp_path, files)
    key_is_valid = False

    def answer(request: httpx.Request) -> httpx.Response:
        return verbose_json("synthetic") if key_is_valid else httpx.Response(401)

    recorder = Recorder(default=answer)
    stt = _stt(recorder)
    for _ in range(RECORDINGS):
        assert run_transcribe(app_conn, connect_app, stt, ing.base_dir).outcome is (
            Outcome.PERMANENT
        )

    for job_id in ing.jobs.values():
        job = job_row(admin_conn, job_id)
        assert (job["state"], job["step"]) == ("failed", "transcribe")
        assert (job["last_error_class"], job["last_error_code"]) == ("permanent", "auth")
    assert transcript_rows(admin_conn) == []
    key_is_valid = True
    assert run_cli(["reprocess", "demo", "--all-failed"]) == EXIT_OK

    for _ in range(RECORDINGS):
        assert run_transcribe(app_conn, connect_app, stt, ing.base_dir).outcome is Outcome.OK

    assert len(transcript_rows(admin_conn)) == RECORDINGS
    assert len(recorder.requests) == 2 * RECORDINGS


def test_groq_429_waits_without_attempt(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    recorder = Recorder(default=httpx.Response(429, headers={"retry-after": str(HINT_S)}))

    outcome = run_transcribe(app_conn, connect_app, _stt(recorder), ing.base_dir)

    assert outcome.outcome is Outcome.RATE_LIMITED
    job = job_row(admin_conn, ing.jobs["call_001"])
    assert (job["state"], job["attempts"], job["rate_limited_waits"]) == ("retry_wait", 0, 1)
    assert seconds_from_now(admin_conn, ing.jobs["call_001"], "next_run_at") >= HINT_S - 1


def test_groq_read_timeout_retries(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})

    def time_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("synthetic", request=request)

    outcome = run_transcribe(app_conn, connect_app, _stt(Recorder(default=time_out)), ing.base_dir)

    assert outcome.outcome is Outcome.TRANSIENT
    job = job_row(admin_conn, ing.jobs["call_001"])
    assert (job["state"], job["attempts"]) == ("retry_wait", 1)
    assert (job["last_error_class"], job["last_error_code"]) == ("transient", "read_timeout")


def test_groq_logs_and_rows_hold_no_key_or_text(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    log_probe: LogProbe,
) -> None:
    files = {f"call_00{n}": default_wav() for n in range(1, 5)}
    ing = ingest_files(app_conn, admin_conn, tmp_path, files)
    recorder = Recorder(
        script=[
            verbose_json(MARKER),
            httpx.Response(401, json={"error": KEY + MARKER}),
            httpx.Response(429, headers={"retry-after": "3600"}),
            httpx.ReadTimeout("synthetic", request=httpx.Request("POST", "https://x.invalid")),
        ]
    )
    stt = _stt(recorder)

    outcomes = {run_transcribe(app_conn, connect_app, stt, ing.base_dir).outcome for _ in range(4)}

    assert outcomes == {
        Outcome.OK,
        Outcome.PERMANENT,
        Outcome.RATE_LIMITED,
        Outcome.TRANSIENT,
    }
    assert logged(log_probe, "job.step_ok")
    needles = [KEY, "gsk_", MARKER]
    assert leaked(log_probe.dump(), needles) == []
    for job_id in ing.jobs.values():
        assert leaked(job_json(admin_conn, job_id), needles) == []
    stored = scalar(admin_conn, "SELECT row_to_json(t)::text FROM transcripts AS t")
    assert leaked(stored, needles) == []
