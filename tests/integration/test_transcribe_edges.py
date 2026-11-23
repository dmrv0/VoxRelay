"""Task 3.1 (builder): transcribe-step cases beyond the acceptance tests (tmp files, fake STT)."""

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.blocking import call_within
from tests.integration.probes import LogProbe
from tests.integration.queue_fixtures import job_json, job_row, logged
from tests.integration.sqlutil import Conn
from tests.integration.transcribe_fixtures import (
    Ingested,
    audio_path,
    default_wav,
    ingest_files,
    insert_transcript,
    run_transcribe,
    transcribe_step,
    transcript_rows,
    zero,
)
from voxrelay.queue.claim import claim_next_job
from voxrelay.queue.model import Outcome, Step
from voxrelay.queue.worker import WorkerConfig, run_once
from voxrelay.stt.audio import ISSUE_MESSAGES, AudioIssue
from voxrelay.stt.fake import FakeSTT
from voxrelay.stt.model import SttRequest

pytestmark = pytest.mark.db


@pytest.mark.parametrize("language", ["tr_TR", "Turkish 1", "", "a" * 17])
def test_a_language_the_table_would_refuse_fails_before_the_stt_call(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    language: str,
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    admin_conn.execute("UPDATE recordings SET language = %s", (language,))
    stt = FakeSTT()

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, ing.jobs["call_001"])
    assert (job["step"], job["state"]) == ("transcribe", "failed")
    assert (job["last_error_class"], job["last_error_code"]) == ("permanent", "language_invalid")
    assert job["last_error_message"] == "language code not allowed"
    assert stt.call_count() == 0
    assert transcript_rows(admin_conn) == []


# English language pack: a language no pack serves fails before any audio work or STT money.


@pytest.mark.parametrize("language", ["xq", "xq-SECRETVALUE", "de-DE"])
def test_an_unsupported_language_fails_before_the_stt_call(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    language: str,
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    admin_conn.execute("UPDATE recordings SET language = %s", (language,))
    stt = FakeSTT()

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, ing.jobs["call_001"])
    assert (job["step"], job["state"]) == ("transcribe", "failed")
    assert (job["last_error_class"], job["last_error_code"]) == (
        "permanent",
        "language_unsupported",
    )
    assert job["last_error_message"] == "language not supported"
    assert "SECRETVALUE" not in job_json(admin_conn, ing.jobs["call_001"])
    assert stt.call_count() == 0
    assert transcript_rows(admin_conn) == []


@pytest.mark.parametrize("language", ["tr", "TR", "tr-TR", "Tr-tr"])
def test_the_stt_gets_the_primary_subtag_and_the_table_keeps_the_tag(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    language: str,
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    admin_conn.execute("UPDATE recordings SET language = %s", (language,))
    stt = FakeSTT()

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert outcome.outcome is Outcome.OK
    (call,) = stt.calls
    assert call.language == "tr"
    (row,) = transcript_rows(admin_conn)
    assert row["language"] == language


# Reviewer fix 1: a transcript stored by another provider is kept, loudly.


def test_a_stored_transcript_of_another_provider_is_skipped_with_a_warning(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    log_probe: LogProbe,
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    recording = ing.recordings["call_001"]
    insert_transcript(admin_conn, "demo", recording, provider="groq", model="whisper-large-v3")
    stt = FakeSTT()

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert outcome.outcome is Outcome.OK
    assert job_row(admin_conn, ing.jobs["call_001"])["step"] == "mask"
    assert stt.call_count() == 0
    (warning,) = logged(log_probe, "transcribe.skipped_other_provider")
    assert warning["level"] == "WARNING"
    assert warning["recording_id"] == str(recording)
    assert warning["tenant_id"] == "demo"
    assert (warning["step"], warning["attempt"]) == ("transcribe", 1)
    assert "groq" not in json.dumps(warning)
    assert len(logged(log_probe, "transcribe.skipped_existing")) == 1
    (row,) = transcript_rows(admin_conn)
    assert row["provider"] == "groq"


def test_a_stored_transcript_of_the_same_provider_is_skipped_without_a_warning(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    log_probe: LogProbe,
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    insert_transcript(admin_conn, "demo", ing.recordings["call_001"], provider="fake")

    outcome = run_transcribe(app_conn, connect_app, FakeSTT(), ing.base_dir)

    assert outcome.outcome is Outcome.OK
    assert len(logged(log_probe, "transcribe.skipped_existing")) == 1
    assert logged(log_probe, "transcribe.skipped_other_provider") == []


# Reviewer fix 2: a symlink inside the base is as unsafe as one that leaves it.


def _symlink_to_an_identical_file(app: Conn, admin: Conn, tmp: Path) -> Ingested:
    wav = default_wav()
    ing = ingest_files(app, admin, tmp, {"call_001": wav})
    path = audio_path(ing.base_dir, "call_001")
    twin = path.with_name("twin.wav")
    twin.write_bytes(wav)  # byte-identical, so the hash would match if the link were followed
    path.unlink()
    path.symlink_to(twin.name)
    return ing


def _symlinked_directory(app: Conn, admin: Conn, tmp: Path) -> Ingested:
    ing = ingest_files(app, admin, tmp, {"call_001": default_wav()})
    recordings = ing.base_dir / "recordings"
    recordings.rename(ing.base_dir / "recordings_real")
    recordings.symlink_to("recordings_real", target_is_directory=True)
    return ing


@pytest.mark.parametrize(
    "setup",
    [
        pytest.param(_symlink_to_an_identical_file, id="file-symlink-inside-base"),
        pytest.param(_symlinked_directory, id="directory-symlink-inside-base"),
    ],
)
def test_a_symlink_inside_the_base_is_unsafe(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    setup: Callable[[Conn, Conn, Path], Ingested],
) -> None:
    ing = setup(app_conn, admin_conn, tmp_path)
    stt = FakeSTT()

    outcome = run_transcribe(app_conn, connect_app, stt, ing.base_dir)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, ing.jobs["call_001"])
    assert (job["step"], job["state"]) == ("transcribe", "failed")
    assert job["last_error_code"] == "audio_unsafe_path"
    assert job["last_error_message"] == ISSUE_MESSAGES[AudioIssue.UNSAFE_PATH]
    assert str(tmp_path) not in job_json(admin_conn, ing.jobs["call_001"])
    assert stt.call_count() == 0
    assert transcript_rows(admin_conn) == []


# Reviewer fix 7: the heartbeat keeps the lease through a provider call longer than the lease.

LEASE_S = 1
STT_SECONDS = 2.5
DEADLINE_S = 30.0


def test_a_stt_call_longer_than_the_lease_keeps_its_lease(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    ing = ingest_files(app_conn, admin_conn, tmp_path, {"call_001": default_wav()})
    thief = connect_app()
    claims: list[Any] = []

    def slow_call(request: SttRequest) -> None:
        time.sleep(STT_SECONDS)  # more than twice the lease
        claims.append(claim_next_job(thief, "w-other", LEASE_S))  # None while the lease is alive

    config = WorkerConfig("w-t", lease_seconds=LEASE_S, heartbeat_seconds=0.2, poll_seconds=0.05)
    registry = {Step.TRANSCRIBE: transcribe_step(FakeSTT(on_call=slow_call), ing.base_dir)}

    outcome = call_within(
        DEADLINE_S, lambda: run_once(app_conn, connect_app, registry, config, rand=zero)
    )

    assert outcome is not None
    assert outcome.outcome is Outcome.OK
    assert claims == [None]
    assert len(transcript_rows(admin_conn)) == 1
    assert job_row(admin_conn, ing.jobs["call_001"])["step"] == "mask"
