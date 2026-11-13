"""Task 3.1: fixtures for the transcribe-step tests (tmp manifest, synthetic WAVs, fixed cipher).

`ingest_files` writes a tmp manifest plus the given files and ingests it through the real ingest
code, so a recording row carries the hash and size a later preflight compares against. Audio
lives under `<tmp>/base/recordings/`; the manifest sits in `<tmp>/base/`, like the real layout.
Everything is synthetic: silence for audio, a letters-only marker for "transcript text".
"""

import base64
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final
from uuid import UUID

from psycopg.rows import dict_row

from tests.fakes.wav import wav_bytes
from tests.integration.sqlutil import Conn, scalar
from tests.support import manifest_entry, write_manifest
from voxrelay.crypto import TranscriptCipher
from voxrelay.ingest import ingest_manifest, load_manifest
from voxrelay.queue.model import Step
from voxrelay.queue.worker import RunOutcome, WorkerConfig, run_once
from voxrelay.steps.base import Registry
from voxrelay.steps.transcribe import TranscribeStep
from voxrelay.stt.audio import MAX_AUDIO_BYTES
from voxrelay.stt.model import Segment, SpeechToText, Transcript

TEST_KEY: Final = bytes(range(32))
TEST_KEY_B64: Final = base64.b64encode(TEST_KEY).decode("ascii")
# Letters only: a digit marker could occur by chance inside a UUID in a log record.
MARKER: Final = "SENTETIKMARKERQX"
AUDIO_SECONDS: Final = 3.0
CONFIG: Final = WorkerConfig("w-t", lease_seconds=5, heartbeat_seconds=0.5, poll_seconds=0.05)
TENANT: Final = "demo"


def zero() -> float:
    """A `rand` that makes retry delays deterministic (full jitter times zero)."""
    return 0.0


def fixed_cipher(key_id: str = "k1") -> TranscriptCipher:
    return TranscriptCipher(key_id, TEST_KEY)


def make_transcript(
    text: str = MARKER, *, duration_s: float = AUDIO_SECONDS, language: str = "tr"
) -> Transcript:
    """A one-segment fake transcript (empty text gives an empty transcript with no segments)."""
    segments = (Segment(start_s=0.0, end_s=duration_s, text=text),) if text else ()
    return Transcript(text=text, segments=segments, language=language, duration_s=duration_s)


def default_wav() -> bytes:
    return wav_bytes(seconds=AUDIO_SECONDS)


@dataclass(frozen=True)
class Ingested:
    """What `ingest_files` created: where the audio lives and the ids per external id."""

    base_dir: Path
    recordings: dict[str, UUID]
    jobs: dict[str, UUID]


def audio_path(base_dir: Path, external_id: str) -> Path:
    return base_dir / "recordings" / f"{external_id}.wav"


def ingest_files(
    app: Conn, admin: Conn, tmp_path: Path, files: Mapping[str, bytes | None]
) -> Ingested:
    """Ingest one demo recording per item; a `None` value means the file does not exist."""
    base_dir = tmp_path / "base"
    for external_id, data in files.items():
        if data is not None:
            path = audio_path(base_dir, external_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    manifest_path = write_manifest(
        base_dir / "manifest.json", [manifest_entry(external_id) for external_id in files]
    )
    ingest_manifest(app, load_manifest(manifest_path), base_dir)
    recordings = {
        str(row[0]): row[1]
        for row in admin.execute(
            "SELECT external_id, id FROM recordings WHERE tenant_id = %s", (TENANT,)
        ).fetchall()
    }
    jobs = {
        external_id: scalar(admin, "SELECT id FROM jobs WHERE recording_id = %s", (recording_id,))
        for external_id, recording_id in recordings.items()
    }
    return Ingested(base_dir, recordings, jobs)


def transcribe_step(
    stt: SpeechToText,
    base_dir: Path,
    *,
    cipher: TranscriptCipher | None = None,
    max_audio_bytes: int = MAX_AUDIO_BYTES,
) -> TranscribeStep:
    return TranscribeStep(stt, cipher or fixed_cipher(), base_dir, max_audio_bytes=max_audio_bytes)


def run_registry(app: Conn, connect: Callable[[], Conn], registry: Registry) -> RunOutcome:
    """One `run_once` pass; fails the test if nothing was claimable."""
    outcome = run_once(app, connect, registry, CONFIG, rand=zero)
    assert outcome is not None, "no job was claimable"
    return outcome


def run_transcribe(  # noqa: PLR0913 - the step's inputs, all optional but the first four
    app: Conn,
    connect: Callable[[], Conn],
    stt: SpeechToText,
    base_dir: Path,
    *,
    cipher: TranscriptCipher | None = None,
    max_audio_bytes: int = MAX_AUDIO_BYTES,
) -> RunOutcome:
    """Run one job through a registry that holds only the transcribe step."""
    step = transcribe_step(stt, base_dir, cipher=cipher, max_audio_bytes=max_audio_bytes)
    return run_registry(app, connect, {Step.TRANSCRIBE: step})


def transcript_rows(admin: Conn) -> list[dict[str, Any]]:
    """Every transcripts row (admin view, all columns), oldest first."""
    with admin.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(
            "SELECT * FROM transcripts ORDER BY created_at, recording_id"
        ).fetchall()


def insert_transcript(admin: Conn, tenant_id: str, recording_id: UUID, **overrides: Any) -> None:
    """Insert a valid synthetic transcripts row (admin); `overrides` replace single columns."""
    values: dict[str, Any] = {
        "tenant_id": tenant_id,
        "recording_id": recording_id,
        "provider": "fake",
        "model": "fake-stt-1",
        "language": "tr",
        "duration_s": 3.0,
        "raw_ciphertext": bytes(16),
        "raw_nonce": bytes(12),
        "key_id": "k1",
        **overrides,
    }
    columns = ", ".join(values)
    marks = ", ".join(f"%({name})s" for name in values)
    admin.execute(f"INSERT INTO transcripts ({columns}) VALUES ({marks})", values)  # noqa: S608
