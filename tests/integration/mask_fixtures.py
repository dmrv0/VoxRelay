"""Task 4.2: fixtures for the mask-step tests (synthetic transcript with segments, run helpers).

Everything is fictional: `tests.mask_data.SYNTH` holds the standard test numbers and made-up
names. `prepare_transcribed` ingests recordings and runs the real transcribe step with a fake
STT, so the mask step is always driven from a genuinely sealed transcript row.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from psycopg.rows import dict_row

from tests.integration.sqlutil import Conn
from tests.integration.transcribe_fixtures import (
    Ingested,
    default_wav,
    fixed_cipher,
    ingest_files,
    run_registry,
    transcribe_step,
)
from tests.mask_data import SEG1, SEG2
from voxrelay.llm.model import NameDetector
from voxrelay.queue.model import Step
from voxrelay.queue.worker import RunOutcome
from voxrelay.steps.mask import MaskStep
from voxrelay.stt.fake import FakeSTT
from voxrelay.stt.model import Segment, Transcript

SYNTH_SEGMENT_SPLIT_S: Final = 1.5
AUDIO_S: Final = 3.0


def synth_transcript() -> Transcript:
    """SYNTH as two timed segments (PII is split across them)."""
    first = Segment(start_s=0.0, end_s=SYNTH_SEGMENT_SPLIT_S, text=SEG1)
    second = Segment(start_s=SYNTH_SEGMENT_SPLIT_S, end_s=AUDIO_S, text=SEG2)
    return Transcript(
        text=SEG1 + " " + SEG2, segments=(first, second), language="tr", duration_s=AUDIO_S
    )


def one_segment_transcript(text: str, *, segment_text: str | None = None) -> Transcript:
    """A transcript with a single segment (`segment_text` overrides the segment's text)."""
    segment = Segment(
        start_s=0.0, end_s=AUDIO_S, text=text if segment_text is None else segment_text
    )
    return Transcript(text=text, segments=(segment,), language="tr", duration_s=AUDIO_S)


@dataclass(frozen=True)
class Prepared:
    """Recordings ingested and transcribed (jobs wait at `mask`) plus the STT that was used."""

    ing: Ingested
    stt: FakeSTT


def prepare_transcribed(  # noqa: PLR0913 - the fixtures every mask test needs
    app: Conn,
    admin: Conn,
    connect: Callable[[], Conn],
    tmp_path: Path,
    transcripts: Mapping[str, Transcript] | Transcript,
    *,
    external_ids: tuple[str, ...] = ("call_001",),
) -> Prepared:
    """Ingest `external_ids`, transcribe each with a fake STT that answers `transcripts`.

    A single `Transcript` is answered for every recording; a mapping is answered in claim order,
    so use it only with one recording (or with identical transcripts).
    """
    ing = ingest_files(app, admin, tmp_path, dict.fromkeys(external_ids, default_wav()))
    script = (
        list(transcripts.values())
        if isinstance(transcripts, Mapping)
        else [transcripts] * len(external_ids)
    )
    stt = FakeSTT(script)
    registry = {Step.TRANSCRIBE: transcribe_step(stt, ing.base_dir)}
    for _ in external_ids:
        run_registry(app, connect, registry)
    return Prepared(ing, stt)


def run_mask(
    app: Conn,
    connect: Callable[[], Conn],
    detector: NameDetector,
    *,
    max_chunk_chars: int | None = None,
    cipher_key_id: str = "k1",
) -> RunOutcome:
    """One `run_once` pass with a registry that holds only the real `MaskStep`."""
    cipher = fixed_cipher(cipher_key_id)
    step = (
        MaskStep(detector, cipher)
        if max_chunk_chars is None
        else MaskStep(detector, cipher, max_chunk_chars=max_chunk_chars)
    )
    return run_registry(app, connect, {Step.MASK: step})


def entity_rows(admin: Conn, recording_id: Any = None) -> list[dict[str, Any]]:
    """Every `pii_entities` row (admin view), in `raw_start` order (per recording)."""
    query = "SELECT * FROM pii_entities"
    params: tuple[Any, ...] = ()
    if recording_id is not None:
        query += " WHERE recording_id = %s"
        params = (recording_id,)
    with admin.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(query + " ORDER BY recording_id, raw_start", params).fetchall()


def transcript_row(admin: Conn, recording_id: Any) -> dict[str, Any]:
    """The one `transcripts` row of a recording (admin view, all columns)."""
    with admin.cursor(row_factory=dict_row) as cursor:
        row = cursor.execute(
            "SELECT * FROM transcripts WHERE recording_id = %s", (recording_id,)
        ).fetchone()
    assert row is not None
    return row
