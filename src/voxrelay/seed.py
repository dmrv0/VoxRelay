"""Synthetic data for the `acme` tenant (requirement R2: a second tenant with its own data).

The rows go through the same `upsert_recording` path as real manifest entries, under acme's own
tenant context, so they are invisible to every other tenant. `call_001` deliberately reuses the
external id of demo's first recording: ids are unique per tenant, not globally. The seed has no
audio (its hash and size are NULL), so each recording gets a job that is born `done` (step
`done`): status lists it, no worker ever claims it, and it is never sent to the CRM. Seeding is
opt-in (`ingest --seed-acme`): ingesting a real manifest never writes demo data by itself.

Each acme recording also gets a fictional transcript (Task 4.2): sealed with acme's AAD, masked by
the real masker (the names are the seed's own, no LLM, no network) and stored with its entity
offsets, so a second tenant has masked text to show. Rows are inserted with `ON CONFLICT DO
NOTHING`: a rerun adds nothing and leaves existing rows as they are.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Final
from uuid import UUID

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from voxrelay.crypto import TranscriptCipher, transcript_aad
from voxrelay.db.tenancy import tenant_tx
from voxrelay.ingest import (
    FileFacts,
    IngestResult,
    ManifestRecording,
    require_tenants,
    upsert_recording,
)
from voxrelay.logging import get_logger
from voxrelay.pii.lang import pack_for
from voxrelay.pii.masker import (
    MASKER_VERSION,
    MaskedTranscript,
    mask_source,
    reference_year,
    verify_masked,
)
from voxrelay.queue.model import Step
from voxrelay.steps.mask import insert_entities
from voxrelay.stt.clean import source_text
from voxrelay.stt.model import Segment, Transcript, transcript_to_bytes

ACME_TENANT_ID: Final = "acme"

NO_AUDIO: Final = FileFacts(sha256_hex=None, size_bytes=None)


def _acme_recording(external_id: str, file: str, recorded_at: str) -> ManifestRecording:
    return ManifestRecording(
        id=external_id,
        tenant_id=ACME_TENANT_ID,
        file=file,
        language="tr",
        channel="phone",
        recorded_at=datetime.fromisoformat(recorded_at),
    )


ACME_RECORDINGS: Final[tuple[ManifestRecording, ...]] = (
    _acme_recording("call_001", "seed/acme_001.wav", "2027-03-08T10:00:00+03:00"),
    _acme_recording("acme_002", "seed/acme_002.wav", "2027-03-08T11:30:00+03:00"),
    _acme_recording("acme_003", "seed/acme_003.wav", "2027-03-09T09:15:00+03:00"),
)

SEED_PROVIDER: Final = "seed"
SEED_MODEL: Final = "synthetic-1"
SEED_DURATION_S: Final = 20.0


@dataclass(frozen=True)
class _SeedTranscript:
    """A fictional transcript and the names in it (the seed's own, standing in for the LLM)."""

    text: str
    names: tuple[str, ...]


# One of each PII type across the three (standard test numbers, made-up people and addresses).
SEED_TRANSCRIPTS: Final[tuple[_SeedTranscript, ...]] = (
    _SeedTranscript(
        "Merhaba, benim adım Selin Aydın. Telefonum 0533 456 78 90, e-posta "
        "selin.aydin@example.com. Kimlik numaram 10000000146.",
        ("Selin Aydın",),
    ),
    _SeedTranscript(
        "Ben Mert Demirci, kartım 4111 1111 1111 1111. Geri dönüş için "
        "mert.demirci@example.com adresine yazın.",
        ("Mert Demirci",),
    ),
    _SeedTranscript(
        "Adım Elif Yıldız. IBAN numaram TR33 0006 1005 1978 6457 8413 26, e-posta "
        "elif.yildiz@example.com.",
        ("Elif Yıldız",),
    ),
)

_INSERT_TRANSCRIPT: Final = """
INSERT INTO transcripts (tenant_id, recording_id, provider, model, language, duration_s,
                         raw_ciphertext, raw_nonce, key_id,
                         masked_text, segments_masked, masked_at, masker_version)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now(), %s)
ON CONFLICT (tenant_id, recording_id) DO NOTHING
"""

log = get_logger(__name__)


def _masked_seed(transcript: Transcript, names: tuple[str, ...], year: int) -> MaskedTranscript:
    """`transcript` cleaned, masked and verified with the one pack of its language."""
    pack = pack_for(transcript.language)
    source = source_text(transcript, language=transcript.language)
    masked = mask_source(source, names, reference_year=year, pack=pack)
    # a seed that leaks is a bug: fail before anything is stored
    verify_masked(masked.text, year, pack=pack)
    return masked


def _seed_transcript(
    conn: Connection[TupleRow],
    cipher: TranscriptCipher,
    recording_id: UUID,
    item: _SeedTranscript,
    year: int,
) -> None:
    """Store `item` for acme's recording unless it already has a transcript."""
    transcript = Transcript(
        text=item.text,
        segments=(Segment(start_s=0.0, end_s=SEED_DURATION_S, text=item.text),),
        language="tr",
        duration_s=SEED_DURATION_S,
    )
    sealed = cipher.seal(
        transcript_to_bytes(transcript), transcript_aad(ACME_TENANT_ID, recording_id)
    )
    masked = _masked_seed(transcript, item.names, year)
    with tenant_tx(conn, ACME_TENANT_ID) as tx:
        inserted = tx.execute(
            _INSERT_TRANSCRIPT,
            (
                ACME_TENANT_ID,
                recording_id,
                SEED_PROVIDER,
                SEED_MODEL,
                transcript.language,
                SEED_DURATION_S,
                sealed.ciphertext,
                sealed.nonce,
                sealed.key_id,
                masked.text,
                Jsonb(masked.segments_json()),
                MASKER_VERSION,
            ),
        )
        if inserted.rowcount == 1:
            insert_entities(tx, ACME_TENANT_ID, recording_id, masked.entities)


def seed_acme(conn: Connection[TupleRow], cipher: TranscriptCipher) -> IngestResult:
    """Insert the acme recordings and transcripts that are missing; a rerun adds nothing."""
    require_tenants(conn, [ACME_TENANT_ID])
    flags: list[bool] = []
    for rec, item in zip(ACME_RECORDINGS, SEED_TRANSCRIPTS, strict=True):
        recording_id, inserted = upsert_recording(
            conn, ACME_TENANT_ID, rec, NO_AUDIO, initial_step=Step.DONE
        )
        flags.append(inserted)
        _seed_transcript(conn, cipher, recording_id, item, reference_year(rec.recorded_at))
    result = IngestResult.from_flags(flags)
    counts = {"inserted": result.inserted, "existing": result.existing}
    log.info("ingest.completed", extra={"tenant_id": ACME_TENANT_ID, **counts})
    return result
