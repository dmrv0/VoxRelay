"""The `mask` step: decrypt the raw transcript, mask it, store text, segments and entity offsets.

Order inside the step (no database transaction across the slow LLM call; a `voxrelay_app`
transaction idle for 30 s is ended by the server):

1. one short `ctx.tx()` reads the sealed transcript and whether it is already masked, and closes;
2. with no transaction open: pick the language pack of `transcripts.language` (none serves it:
   `permanent` `language_unsupported`, no detector call), decrypt, build the source text
   (hallucinations dropped), pre-mask it (`premask_for_llm`: numbers and e-mails become
   placeholders), ask the name detector about each chunk of the pre-masked text (the model never
   sees a number, an e-mail or the raw text), check the lease between calls, mask, verify;
3. the `UPDATE transcripts` and the `INSERT INTO pii_entities` are the step's `persist`: the
   worker runs them in the fenced transaction right after `advance`, so masked text, entities and
   the job moving on commit together or not at all.

A transcript is skipped only when its stored `masker_version` equals `MASKER_VERSION`; any other
(NULL for rows masked before versioning, an older number) is masked again, and the same fenced
transaction replaces the masked columns and the recording's `pii_entities` (an RLS-scoped DELETE).

A detector failure propagates as its `StepError` (retry, rate limit or permanent) and nothing is
stored: unmasked text never reaches `masked_text`. A transcript masked with the current version
is never recomputed. Every recording is its own set of detector calls; no name crosses
recordings. Only ids are logged; the plaintext lives inside this function and leaves it only as
masked text.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final
from uuid import UUID

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from voxrelay.crypto import CryptoError, Sealed, TranscriptCipher, transcript_aad
from voxrelay.llm.model import NameDetector, NameRequest
from voxrelay.logging import get_logger
from voxrelay.pii.masker import (
    MASKER_VERSION,
    MAX_CHUNK_CHARS,
    Entity,
    MaskedTranscript,
    MaskIncomplete,
    chunk_text,
    mask_source,
    premask_for_llm,
    reference_year,
    verify_masked,
)
from voxrelay.queue.errors import PermanentError
from voxrelay.steps.base import StepContext, StepResult, require_pack
from voxrelay.stt.clean import source_text
from voxrelay.stt.model import Transcript, transcript_from_bytes

_SELECT_TRANSCRIPT: Final = """
SELECT t.raw_ciphertext, t.raw_nonce, t.key_id, t.masker_version, r.recorded_at, t.language
  FROM transcripts AS t
  JOIN recordings AS r ON r.tenant_id = t.tenant_id AND r.id = t.recording_id
 WHERE t.tenant_id = %s AND t.recording_id = %s
"""
_UPDATE_TRANSCRIPT: Final = """
UPDATE transcripts SET masked_text = %s, segments_masked = %s, masked_at = now(),
                       masker_version = %s
 WHERE tenant_id = %s AND recording_id = %s AND masker_version IS DISTINCT FROM %s
"""
_DELETE_ENTITIES: Final = "DELETE FROM pii_entities WHERE tenant_id = %s AND recording_id = %s"
INSERT_ENTITY: Final = """
INSERT INTO pii_entities (tenant_id, recording_id, type, detector,
                          raw_start, raw_end, masked_start, masked_end)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""

log = get_logger(__name__)


class MaskConflict(Exception):
    """The transcript was masked by someone else in between; the retry finds it and skips."""


@dataclass(frozen=True)
class _Row:
    sealed: Sealed
    current: bool  # already masked with this `MASKER_VERSION`
    year: int  # the year of the call in Europe/Istanbul: dates are measured against it
    language: str  # `transcripts.language`, the recording's tag as given: it picks the pack


@dataclass(frozen=True)
class _Stored:
    """The masked output; `persist` runs inside the fenced transaction."""

    tenant_id: str
    recording_id: UUID
    result: MaskedTranscript

    def persist(self, tx: Connection[TupleRow]) -> None:
        updated = tx.execute(
            _UPDATE_TRANSCRIPT,
            (
                self.result.text,
                Jsonb(self.result.segments_json()),
                MASKER_VERSION,
                self.tenant_id,
                self.recording_id,
                MASKER_VERSION,
            ),
        )
        if updated.rowcount != 1:
            raise MaskConflict
        tx.execute(_DELETE_ENTITIES, (self.tenant_id, self.recording_id))
        insert_entities(tx, self.tenant_id, self.recording_id, self.result.entities)


def insert_entities(
    tx: Connection[TupleRow], tenant_id: str, recording_id: UUID, entities: Sequence[Entity]
) -> None:
    """One `pii_entities` row per entity (type, detector, offsets; never a value)."""
    with tx.cursor() as cursor:
        cursor.executemany(
            INSERT_ENTITY,
            [
                (
                    tenant_id,
                    recording_id,
                    entity.type.value,
                    entity.detector.value,
                    entity.raw_start,
                    entity.raw_end,
                    entity.masked_start,
                    entity.masked_end,
                )
                for entity in entities
            ],
        )


def _load(ctx: StepContext) -> _Row:
    """Read the transcript row in one short tenant transaction."""
    lease = ctx.lease
    with ctx.tx() as tx:
        row = tx.execute(_SELECT_TRANSCRIPT, (lease.tenant_id, lease.recording_id)).fetchone()
    if row is None:
        raise PermanentError("transcript_missing", "transcript row not found")
    return _Row(
        Sealed(row[2], bytes(row[1]), bytes(row[0])),
        row[3] == MASKER_VERSION,
        reference_year(row[4]),
        row[5],
    )


def _open(ctx: StepContext, cipher: TranscriptCipher, sealed: Sealed) -> Transcript:
    lease = ctx.lease
    try:
        plain = cipher.open(sealed, transcript_aad(lease.tenant_id, lease.recording_id))
    except CryptoError as exc:
        raise PermanentError(exc.code, "transcript cannot be decrypted") from None
    try:
        return transcript_from_bytes(plain)
    except ValueError:
        raise PermanentError("transcript_invalid", "stored transcript unreadable") from None


@dataclass(frozen=True)
class MaskStep:
    """A `StepHandler`: mask one recording's transcript."""

    names: NameDetector
    cipher: TranscriptCipher
    max_chunk_chars: int = MAX_CHUNK_CHARS

    def _detect(self, ctx: StepContext, code: str, pre_masked: str) -> list[str]:
        found: list[str] = []
        for chunk in chunk_text(pre_masked, self.max_chunk_chars):
            ctx.check_lease()
            request = NameRequest(ctx.lease.recording_id, chunk, code)
            found.extend(self.names.detect_names(request))
        return found

    def _mask(self, ctx: StepContext, row: _Row) -> _Stored:
        """Decrypt, ask the detector and mask; nothing here holds a database transaction."""
        pack = require_pack(row.language)  # before any detector call
        transcript = _open(ctx, self.cipher, row.sealed)
        source = source_text(transcript, language=row.language)
        try:
            names = self._detect(ctx, pack.code, premask_for_llm(source.text, row.year, pack=pack))
            ctx.check_lease()
            result = mask_source(source, names, reference_year=row.year, pack=pack)
            verify_masked(result.text, row.year, pack=pack)
        except MaskIncomplete:  # a fixed point that never settles, or something left behind
            raise PermanentError("mask_incomplete", "masking left detectable pii") from None
        return _Stored(ctx.lease.tenant_id, ctx.lease.recording_id, result)

    def __call__(self, ctx: StepContext) -> StepResult:
        row = _load(ctx)
        if row.current:
            lease = ctx.lease
            log.info(
                "mask.skipped_existing",
                extra={
                    "tenant_id": lease.tenant_id,
                    "recording_id": str(lease.recording_id),
                    "step": lease.step.value,
                    "attempt": lease.attempt,
                },
            )
            return StepResult()
        return StepResult(persist=self._mask(ctx, row).persist)
