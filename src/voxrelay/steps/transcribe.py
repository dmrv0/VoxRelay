"""The `transcribe` step: preflight the audio, call the provider, store the raw transcript sealed.

Order inside the step (PLAN section 6 "no DB transaction across slow calls"; a `voxrelay_app`
transaction idle for 30 s is ended by the server):

1. one short `ctx.tx()` reads the recording and whether a transcript is already stored, and closes;
2. with no transaction open: read the file, run the preflight, check the lease, call the provider,
   encrypt, check the lease;
3. the `INSERT` is the step's `persist`: the worker runs it inside the fenced transaction right
   after `advance`, so the transcript and the job moving to `mask` commit together or not at all.

A recording whose transcript is stored is never transcribed again: the step then returns without
touching the file or the provider (reprocess after a later failure, a retry after a lost commit
acknowledgement). Every recording is its own call: nothing is looked up by audio hash.

The provider gets the verified bytes (`SttRequest.audio`), never a path, so what is sent is exactly
what was hashed. A language no pack serves (`voxrelay.pii.lang`) is `permanent`
`language_unsupported` before the audio is read; the provider gets the pack code, the lower-cased
primary subtag (`en-US` is `en`), and `transcripts.language` keeps the recording's tag as given.
Only ids are logged; the transcript text exists in memory inside this function and leaves it only
as ciphertext. Every audio problem is `permanent` (see `voxrelay.stt.audio`).
"""

import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Final
from uuid import UUID

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.crypto import Sealed, TranscriptCipher, transcript_aad
from voxrelay.ingest import IngestError, locate_audio, open_audio_nofollow
from voxrelay.logging import get_logger
from voxrelay.queue.errors import PermanentError
from voxrelay.steps.base import StepContext, StepResult, require_pack
from voxrelay.stt.audio import MAX_AUDIO_BYTES, AudioError, AudioIssue, WavInfo, preflight
from voxrelay.stt.model import (
    LANGUAGE_RE,
    SpeechToText,
    SttRequest,
    transcript_to_bytes,
)

DEFAULT_AUDIO_BASE_DIR: Final = Path("/app")  # manifest file paths are relative to it

READ_CHUNK_BYTES: Final = 1024 * 1024

_SELECT_RECORDING: Final = """
SELECT r.file_path, r.audio_sha256, r.size_bytes, r.language,
       (SELECT t.provider FROM transcripts AS t
         WHERE t.tenant_id = r.tenant_id AND t.recording_id = r.id)
  FROM recordings AS r
 WHERE r.tenant_id = %s AND r.id = %s
"""
# Plain INSERT, no ON CONFLICT: two passing fences cannot exist, so a conflict is a bug that must
# surface (transient `unexpected_error`); the next try then finds the row and skips.
_INSERT_TRANSCRIPT: Final = """
INSERT INTO transcripts (tenant_id, recording_id, provider, model, language, duration_s,
                         raw_ciphertext, raw_nonce, key_id)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""

log = get_logger(__name__)


def _read_bounded(descriptor: int, limit: int) -> bytes:
    """Read the rest of `descriptor`; `TOO_LARGE` as soon as more than `limit` bytes came out."""
    chunks: list[bytes] = []
    total = 0
    while chunk := os.read(descriptor, READ_CHUNK_BYTES):
        total += len(chunk)
        if total > limit:
            raise AudioError(AudioIssue.TOO_LARGE)
        chunks.append(chunk)
    return b"".join(chunks)


def _read_regular_file(descriptor: int, max_bytes: int) -> bytes:
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode):  # a directory, a named pipe or a device
        raise AudioError(AudioIssue.MISSING)
    if info.st_size > max_bytes:  # nothing is read
        raise AudioError(AudioIssue.TOO_LARGE)
    return _read_bounded(descriptor, max_bytes)


def read_audio(base_dir: Path, file_path: str, *, max_bytes: int) -> bytes:
    """Read a recording's bytes: inside `base_dir`, a regular file, at most `max_bytes` long.

    Raises `AudioError`: `UNSAFE_PATH` (escape, absolute path, or a symlink anywhere on the path,
    inside `base_dir` too), `MISSING` (absent, a directory, a pipe or a device) and `TOO_LARGE`.
    Uses the same path rules and no-follow open as ingest, so the step looks at the file the way
    ingest hashed it.
    """
    try:
        descriptor = open_audio_nofollow(locate_audio(base_dir, file_path))
    except IngestError:  # the only code either function raises is `unsafe_path`
        raise AudioError(AudioIssue.UNSAFE_PATH) from None
    if descriptor is None:
        raise AudioError(AudioIssue.MISSING)
    try:
        return _read_regular_file(descriptor, max_bytes)
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class _Recording:
    """The columns of the recording row the step needs."""

    file_path: str
    audio_sha256: str | None
    size_bytes: int | None
    language: str
    stored_provider: str | None  # the provider of the stored transcript, `None` if there is none


def _load_recording(ctx: StepContext) -> _Recording:
    """Read the recording in one short tenant transaction that is closed before any slow work."""
    lease = ctx.lease
    with ctx.tx() as tx:
        row = tx.execute(_SELECT_RECORDING, (lease.tenant_id, lease.recording_id)).fetchone()
    if row is None:
        raise PermanentError("recording_missing", "recording row not found")
    return _Recording(*row)


@dataclass(frozen=True)
class _Stored:
    """The `transcripts` row the step made; `insert` runs inside the fenced transaction."""

    tenant_id: str
    recording_id: UUID
    provider: str
    model: str
    language: str
    duration_s: float
    sealed: Sealed

    def insert(self, tx: Connection[TupleRow]) -> None:
        tx.execute(
            _INSERT_TRANSCRIPT,
            (
                self.tenant_id,
                self.recording_id,
                self.provider,
                self.model,
                self.language,
                self.duration_s,
                self.sealed.ciphertext,
                self.sealed.nonce,
                self.sealed.key_id,
            ),
        )


@dataclass(frozen=True)
class TranscribeStep:
    """A `StepHandler`: transcribe one recording and store the sealed raw transcript."""

    stt: SpeechToText
    cipher: TranscriptCipher
    audio_base_dir: Path
    max_audio_bytes: int = MAX_AUDIO_BYTES

    def _verified_audio(self, rec: _Recording) -> tuple[bytes, WavInfo]:
        """The file's bytes and header if they are the ingested, transcribable audio."""
        try:
            if rec.audio_sha256 is None or rec.size_bytes is None:  # no file at ingest
                raise AudioError(AudioIssue.MISSING)
            data = read_audio(self.audio_base_dir, rec.file_path, max_bytes=self.max_audio_bytes)
            info = preflight(data, expected_sha256=rec.audio_sha256, expected_size=rec.size_bytes)
        except AudioError as exc:
            raise exc.to_step_error() from None
        return data, info

    def _transcribe(self, ctx: StepContext, rec: _Recording) -> _Stored:
        """Preflight, transcribe and seal; nothing here holds a database transaction."""
        lease = ctx.lease
        if LANGUAGE_RE.match(rec.language) is None:  # the table would refuse it after the STT call
            raise PermanentError("language_invalid", "language code not allowed")
        code = require_pack(rec.language).code  # no STT money on a recording nobody can mask
        data, info = self._verified_audio(rec)
        ctx.check_lease()
        request = SttRequest(lease.recording_id, data, info.duration_s, code)
        transcript = self.stt.transcribe(request)
        aad = transcript_aad(lease.tenant_id, lease.recording_id)
        sealed = self.cipher.seal(transcript_to_bytes(transcript), aad)
        ctx.check_lease()
        return _Stored(
            lease.tenant_id,
            lease.recording_id,
            self.stt.provider,
            self.stt.model,
            rec.language,
            info.duration_s,
            sealed,
        )

    def _log_skip(self, ctx: StepContext, stored_provider: str) -> None:
        """Log that a stored transcript is kept; warn if another provider made it.

        The provider's name is not logged (it is not an allow-listed field): the event says it.
        """
        lease = ctx.lease
        fields = {
            "tenant_id": lease.tenant_id,
            "recording_id": str(lease.recording_id),
            "step": lease.step.value,
            "attempt": lease.attempt,
        }
        log.info("transcribe.skipped_existing", extra=fields)
        if stored_provider != self.stt.provider:
            log.warning("transcribe.skipped_other_provider", extra=fields)

    def __call__(self, ctx: StepContext) -> StepResult:
        rec = _load_recording(ctx)
        if rec.stored_provider is not None:
            self._log_skip(ctx, rec.stored_provider)
            return StepResult()
        return StepResult(persist=self._transcribe(ctx, rec).insert)
