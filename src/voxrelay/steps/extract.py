"""The `extract` step: masked transcript in, meeting intent and frozen complaint summary out.

Order inside the step (no database transaction across the slow LLM call):

1. one short `ctx.tx()` reads `masked_text` (never a `raw_*` column: this module builds no cipher)
   and the recording's current extraction, then closes;
2. with no transaction open: pick the language pack of `transcripts.language` (none serves it:
   `permanent` `language_unsupported`, no model call), check the lease, ask the extractor once
   (the prompt of that language), check the lease again, re-mask the English summary with every
   summary pack to their shared fixed point and the meeting phrase with the call's pack
   (`mask_with_packs`, reference year of the call) and verify them;
3. the DELETE and INSERT of `meetings`, `complaints` and `extractions` (the meeting resolved
   by the pure `resolve_request`, with its frozen booking note) are the step's `persist`: they
   run in the fenced transaction right after `advance`, so the frozen summary and the job moving on
   commit together or not at all, before any CRM call can exist.

A recording that already has CRM writes (`crm.written.CRM_WRITTEN`) is never re-extracted: a stale
extraction there is `PermanentError("not_rewindable")` before the LLM call, and `persist` checks
again inside the fenced transaction (a row may appear while the model answers).

An extraction is skipped only when its `extractor_version` is `EXTRACTOR_VERSION` and its
`masker_version` equals the transcript's; anything else (no row, or stale after a rewind or a
re-mask) is computed again and replaced in `_Stored.persist`, the one place that writes. An empty
transcript is stored as "no meeting, no complaint" without a call. Every recording is its own
call: no cache by content. Only ids are logged, never text, summaries or intent fields.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Final
from uuid import UUID

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from voxrelay.crm.written import CRM_WRITTEN
from voxrelay.llm.extract_model import (
    EXTRACTOR_VERSION,
    CallExtraction,
    ExtractRequest,
    IntentExtractor,
)
from voxrelay.logging import get_logger
from voxrelay.pii.lang import LanguagePack
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import MaskIncomplete, mask_with_packs, reference_year
from voxrelay.queue.errors import PermanentError
from voxrelay.scheduling.model import RequestedWindow, Unresolved
from voxrelay.scheduling.resolve import booking_note, resolve_request
from voxrelay.steps.base import StepContext, StepResult, require_pack

MAX_EXTRACT_CHARS: Final = 10_000

_SELECT_TRANSCRIPT: Final = """
SELECT t.masked_text, t.masker_version, t.language, r.recorded_at,
       e.extractor_version, e.masker_version
  FROM transcripts AS t
  JOIN recordings AS r ON r.tenant_id = t.tenant_id AND r.id = t.recording_id
  LEFT JOIN extractions AS e ON e.tenant_id = t.tenant_id AND e.recording_id = t.recording_id
 WHERE t.tenant_id = %s AND t.recording_id = %s
"""
_CRM_WRITTEN: Final = (
    f"SELECT {CRM_WRITTEN} FROM (SELECT %s::text AS tenant_id, %s::uuid AS recording_id) AS j"  # noqa: S608
)
_DELETE_MEETING: Final = "DELETE FROM meetings WHERE tenant_id = %s AND recording_id = %s"
_INSERT_MEETING: Final = """
INSERT INTO meetings (tenant_id, recording_id, requested_kind, requested_start, requested_end,
                      requested_phrase, note, status, follow_up_reason)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
"""
_DELETE_COMPLAINT: Final = "DELETE FROM complaints WHERE tenant_id = %s AND recording_id = %s"
_DELETE_EXTRACTION: Final = "DELETE FROM extractions WHERE tenant_id = %s AND recording_id = %s"
_INSERT_EXTRACTION: Final = """
INSERT INTO extractions (tenant_id, recording_id, provider, model, extractor_version,
                         masker_version, intent, has_meeting, has_complaint, complaint_summary)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""
_INSERT_COMPLAINT: Final = (
    "INSERT INTO complaints (tenant_id, recording_id, summary) VALUES (%s, %s, %s)"
)

# The packs the complaint summary is masked and verified with, in order. The summary is always
# English (the prompt asks for it in every language), whatever the call's language, and may repeat
# the caller's Turkish words: both packs' rules run on it (`mask_with_packs`).
_SUMMARY_PACKS: Final[tuple[LanguagePack, ...]] = (TURKISH, ENGLISH)

NOT_REWINDABLE: Final = "not_rewindable"
_NOT_REWINDABLE_MESSAGE: Final = "recording has crm writes"

log = get_logger(__name__)


def _crm_written(tx: Connection[TupleRow], key: tuple[str, UUID]) -> bool:
    row = tx.execute(_CRM_WRITTEN, key).fetchone()
    return bool(row is not None and row[0])


@dataclass(frozen=True)
class _Row:
    text: str
    language: str
    masker_version: int
    recorded_at: datetime
    year: int  # the year of the call in Europe/Istanbul: dates are measured against it
    current: bool  # extracted with this `EXTRACTOR_VERSION` from this `masker_version`
    crm_written: bool  # the CRM holds (or may hold) records of this recording


@dataclass(frozen=True)
class _Stored:
    """The frozen extraction; `persist` runs inside the fenced transaction."""

    tenant_id: str
    recording_id: UUID
    provider: str
    model: str
    masker_version: int
    result: CallExtraction
    requested: RequestedWindow | Unresolved | None

    def persist(self, tx: Connection[TupleRow]) -> None:
        key = (self.tenant_id, self.recording_id)
        if _crm_written(tx, key):  # a row may have appeared while the model was answering
            raise PermanentError(NOT_REWINDABLE, _NOT_REWINDABLE_MESSAGE)
        summary = self.result.complaint.summary
        tx.execute(_DELETE_MEETING, key)
        tx.execute(_DELETE_COMPLAINT, key)
        tx.execute(_DELETE_EXTRACTION, key)
        tx.execute(
            _INSERT_EXTRACTION,
            (
                *key,
                self.provider,
                self.model,
                EXTRACTOR_VERSION,
                self.masker_version,
                Jsonb(self.result.model_dump(mode="json")),
                self.result.has_meeting,
                self.result.complaint.present,
                summary,
            ),
        )
        if summary is not None:
            tx.execute(_INSERT_COMPLAINT, (*key, summary))
        if self.requested is not None:
            tx.execute(_INSERT_MEETING, (*key, *self._meeting_values(self.requested)))

    def _meeting_values(self, requested: RequestedWindow | Unresolved) -> tuple[object, ...]:
        phrase = self.result.meeting.raw_phrase
        if isinstance(requested, Unresolved):
            return (None, None, None, phrase, None, "needs_follow_up", requested.reason)
        values = (requested.kind.value, requested.start, requested.end, phrase)
        return (*values, booking_note(requested), "pending", None)


def _load(ctx: StepContext) -> _Row:
    """Read the masked transcript and the current extraction in one short tenant transaction."""
    lease = ctx.lease
    with ctx.tx() as tx:
        key = (lease.tenant_id, lease.recording_id)
        row = tx.execute(_SELECT_TRANSCRIPT, key).fetchone()
        written = _crm_written(tx, key)
    if row is None:
        raise PermanentError("transcript_missing", "transcript row not found")
    text: str | None = row[0]
    masker_version: int | None = row[1]
    if text is None or masker_version is None:
        raise PermanentError("transcript_not_masked", "transcript is not masked yet")
    recorded_at: datetime = row[3]
    current = row[4] == EXTRACTOR_VERSION and row[5] == masker_version
    year = reference_year(recorded_at)
    return _Row(text, row[2], masker_version, recorded_at, year, current, written)


def _remask(extraction: CallExtraction, year: int, pack: LanguagePack) -> CallExtraction:
    """Mask the summary and the phrase again: the model may have repeated or invented PII.

    The summary goes through every pack of `_SUMMARY_PACKS` to their shared fixed point, the
    phrase (the caller's own words) through the call's `pack`; each is verified with its packs.
    """
    meeting, complaint = extraction.meeting, extraction.complaint
    summary, phrase = complaint.summary, meeting.raw_phrase
    try:
        if summary is not None:
            summary = mask_with_packs(summary, _SUMMARY_PACKS, reference_year=year)
        if phrase is not None:
            phrase = mask_with_packs(phrase, (pack,), reference_year=year)
    except MaskIncomplete:
        raise PermanentError("mask_incomplete", "masking left detectable pii") from None
    return extraction.model_copy(
        update={
            "meeting": meeting.model_copy(update={"raw_phrase": phrase}),
            "complaint": complaint.model_copy(update={"summary": summary}),
        }
    )


def _log_skipped(ctx: StepContext) -> None:
    lease = ctx.lease
    log.info(
        "extract.skipped_existing",
        extra={
            "tenant_id": lease.tenant_id,
            "recording_id": str(lease.recording_id),
            "step": lease.step.value,
            "attempt": lease.attempt,
        },
    )


@dataclass(frozen=True)
class ExtractStep:
    """A `StepHandler`: extract the meeting intent and the complaint of one recording."""

    extractor: IntentExtractor
    max_chars: int = MAX_EXTRACT_CHARS

    def _extract(self, ctx: StepContext, row: _Row) -> CallExtraction:
        """Ask the extractor (no transaction open) and re-mask what it answered."""
        pack = require_pack(row.language)  # before the model call: no quota on a refused language
        if row.text.strip() == "":
            return CallExtraction.empty()
        if len(row.text) > self.max_chars:
            raise PermanentError("transcript_too_long", "transcript exceeds the extraction limit")
        ctx.check_lease()
        request = ExtractRequest(ctx.lease.recording_id, row.text, pack.code)
        answer = self.extractor.extract(request)
        ctx.check_lease()
        return _remask(answer, row.year, pack)

    def __call__(self, ctx: StepContext) -> StepResult:
        row = _load(ctx)
        if row.current:
            _log_skipped(ctx)
            return StepResult()
        if row.crm_written:  # before any model call: no quota spent on a refused rewind
            raise PermanentError(NOT_REWINDABLE, _NOT_REWINDABLE_MESSAGE)
        result = self._extract(ctx, row)
        requested = resolve_request(result.meeting, row.recorded_at)
        stored = _Stored(
            ctx.lease.tenant_id,
            ctx.lease.recording_id,
            self.extractor.provider,
            self.extractor.model,
            row.masker_version,
            result,
            requested,
        )
        return StepResult(persist=stored.persist)
