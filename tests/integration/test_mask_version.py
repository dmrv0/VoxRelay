"""Task 4.4 (M7, L14): masker version, re-masking stale rows, the delete path, the seed.

Real database, real `MaskStep`, fake name detector, fake STT. Transcripts are fictional
(`tests.mask_data`). A row with `masker_version` NULL, or any version other than the current one,
is stale: the step masks it again inside the fenced transaction and replaces the recording's
`pii_entities`; a row with the current version is skipped, as before.
"""

import contextlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, LiteralString
from uuid import UUID

import pytest
from psycopg import errors

from tests.cli_util import run_cli
from tests.integration.mask_fixtures import (
    Prepared,
    entity_rows,
    prepare_transcribed,
    run_mask,
    synth_transcript,
    transcript_row,
)
from tests.integration.pii_fixtures import insert_entity
from tests.integration.probes import LogProbe
from tests.integration.queue_fixtures import job_row, logged
from tests.integration.sqlutil import Conn, column, insert_recording, scalar
from tests.integration.transcribe_fixtures import fixed_cipher, insert_transcript
from tests.mask_data import SYNTH_MASKED, current_masker_version
from voxrelay.db.tenancy import tenant_tx
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.pii.masker import MaskedSegment, MaskedTranscript, MaskIncomplete
from voxrelay.queue.errors import PermanentError
from voxrelay.queue.model import Outcome, Step
from voxrelay.seed import seed_acme

pytestmark = pytest.mark.db

NAMES = ("Zeynep Kaya",)
EXIT_OK = 0
STALE_TEXT = "eski maske"
STALE_START = 900
ACME_TRANSCRIPTS = 3


def _tuples(rows: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (r["type"], r["detector"], r["raw_start"], r["raw_end"], r["masked_start"], r["masked_end"])
        for r in rows
    ]


def _masked_once(
    app: Conn, admin: Conn, connect: Callable[[], Conn], tmp_path: Path
) -> tuple[Prepared, UUID, list[tuple[Any, ...]]]:
    """Ingest, transcribe and mask the synthetic recording; return it and its entities."""
    prepared = prepare_transcribed(app, admin, connect, tmp_path, synth_transcript())
    recording = prepared.ing.recordings["call_001"]
    assert run_mask(app, connect, FakeNameDetector([NAMES])).outcome is Outcome.OK
    # Builder fix: only this recording's entities (the acme test seeds 13 more, in another tenant).
    return prepared, recording, _tuples(entity_rows(admin, recording))


def _make_stale(admin: Conn, prepared: Prepared, recording: UUID) -> None:
    """Back to an old masker's output: other text, an extra entity, no version; job at `mask`."""
    admin.execute(
        "UPDATE transcripts SET masked_text = %s, segments_masked = '[]'::jsonb,"
        " masker_version = NULL WHERE recording_id = %s",
        (STALE_TEXT, recording),
    )
    insert_entity(
        admin,
        "demo",
        recording,
        raw_start=STALE_START,
        raw_end=STALE_START + 4,
        masked_start=STALE_START,
        masked_end=STALE_START + 6,
    )
    admin.execute(
        "UPDATE jobs SET step = 'mask', state = 'queued', next_run_at = now() WHERE id = %s",
        (prepared.ing.jobs["call_001"],),
    )


# ---------------------------------------------------------------------------------------------
# schema


def test_masker_version_column_is_nullable(admin_conn: Conn) -> None:
    rows = admin_conn.execute(
        "SELECT is_nullable FROM information_schema.columns"
        " WHERE table_schema = 'public' AND table_name = 'transcripts'"
        " AND column_name = 'masker_version'"
    ).fetchall()

    assert rows == [("YES",)]


def test_a_new_transcript_row_has_no_masker_version(admin_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", recording)

    assert scalar(admin_conn, "SELECT masker_version FROM transcripts") is None


def test_app_may_set_the_masker_version_with_the_masked_columns(
    admin_conn: Conn, app_conn: Conn
) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", recording)

    with tenant_tx(app_conn, "demo") as tx:
        tx.execute(
            "UPDATE transcripts SET masked_text = 'x', segments_masked = '[]'::jsonb,"
            " masked_at = now(), masker_version = %s",
            (current_masker_version(),),
        )

    assert scalar(admin_conn, "SELECT masker_version FROM transcripts") == current_masker_version()


# ---------------------------------------------------------------------------------------------
# the step


def test_mask_stores_the_masker_version(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    _, recording, _ = _masked_once(app_conn, admin_conn, connect_app, tmp_path)

    assert transcript_row(admin_conn, recording)["masker_version"] == current_masker_version()


def test_stale_row_is_remasked_and_its_entities_replaced_without_an_stt_call(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared, recording, entities = _masked_once(app_conn, admin_conn, connect_app, tmp_path)
    _make_stale(admin_conn, prepared, recording)
    detector = FakeNameDetector([NAMES])

    outcome = run_mask(app_conn, connect_app, detector)

    assert (outcome.step, outcome.outcome) == (Step.MASK, Outcome.OK)
    row = transcript_row(admin_conn, recording)
    assert row["masked_text"] == SYNTH_MASKED
    assert row["masker_version"] == current_masker_version()
    assert _tuples(entity_rows(admin_conn)) == entities
    assert detector.call_count() == 1
    assert prepared.stt.call_count() == 1
    assert job_row(admin_conn, prepared.ing.jobs["call_001"])["step"] == "extract"


def test_a_failing_remask_leaves_the_stale_row_exactly_as_it_was(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    prepared, recording, _ = _masked_once(app_conn, admin_conn, connect_app, tmp_path)
    _make_stale(admin_conn, prepared, recording)
    stale_entities = _tuples(entity_rows(admin_conn))

    outcome = run_mask(app_conn, connect_app, FakeNameDetector([PermanentError("auth")]))

    assert outcome.outcome is Outcome.PERMANENT
    row = transcript_row(admin_conn, recording)
    assert row["masked_text"] == STALE_TEXT
    assert row["masker_version"] is None
    assert _tuples(entity_rows(admin_conn)) == stale_entities
    job = job_row(admin_conn, prepared.ing.jobs["call_001"])
    assert (job["step"], job["state"], job["last_error_code"]) == ("mask", "failed", "auth")


def test_reprocess_remasks_a_stale_row_and_never_repeats_stt(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    cli_env: str,
) -> None:
    prepared, recording, entities = _masked_once(app_conn, admin_conn, connect_app, tmp_path)
    _make_stale(admin_conn, prepared, recording)
    failed = run_mask(app_conn, connect_app, FakeNameDetector([PermanentError("auth")]))
    assert failed.outcome is Outcome.PERMANENT
    assert run_cli(["reprocess", "demo", "call_001"]) == EXIT_OK

    healed = run_mask(app_conn, connect_app, FakeNameDetector([NAMES]))

    assert (healed.step, healed.outcome) == (Step.MASK, Outcome.OK)
    row = transcript_row(admin_conn, recording)
    assert row["masked_text"] == SYNTH_MASKED
    assert row["masker_version"] == current_masker_version()
    assert _tuples(entity_rows(admin_conn)) == entities
    assert prepared.stt.call_count() == 1
    assert job_row(admin_conn, prepared.ing.jobs["call_001"])["step"] == "extract"


def test_a_row_with_the_current_version_is_skipped_even_if_other_columns_differ(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    log_probe: LogProbe,
) -> None:
    prepared, recording, entities = _masked_once(app_conn, admin_conn, connect_app, tmp_path)
    admin_conn.execute("UPDATE transcripts SET masked_text = %s", (STALE_TEXT,))
    admin_conn.execute(
        "UPDATE jobs SET step = 'mask', state = 'queued', next_run_at = now() WHERE id = %s",
        (prepared.ing.jobs["call_001"],),
    )
    detector = FakeNameDetector([NAMES])

    outcome = run_mask(app_conn, connect_app, detector)

    assert outcome.outcome is Outcome.OK
    assert detector.call_count() == 0
    assert transcript_row(admin_conn, recording)["masked_text"] == STALE_TEXT
    assert _tuples(entity_rows(admin_conn)) == entities
    (entry,) = logged(log_probe, "mask.skipped_existing")
    assert entry["recording_id"] == str(recording)


def test_remasking_one_tenant_leaves_another_tenants_rows_alone(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    seed_acme(app_conn, fixed_cipher())
    acme_before = admin_conn.execute(
        "SELECT recording_id, masked_text FROM transcripts WHERE tenant_id = 'acme'"
        " ORDER BY recording_id"
    ).fetchall()
    acme_entities = admin_conn.execute(
        "SELECT recording_id, raw_start, raw_end, masked_start, masked_end FROM pii_entities"
        " WHERE tenant_id = 'acme' ORDER BY recording_id, raw_start"
    ).fetchall()
    assert len(acme_before) == ACME_TRANSCRIPTS
    prepared, recording, entities = _masked_once(app_conn, admin_conn, connect_app, tmp_path)
    _make_stale(admin_conn, prepared, recording)

    outcome = run_mask(app_conn, connect_app, FakeNameDetector([NAMES]))

    assert outcome.outcome is Outcome.OK
    assert transcript_row(admin_conn, recording)["masked_text"] == SYNTH_MASKED
    assert _tuples(entity_rows(admin_conn, recording)) == entities
    assert (
        admin_conn.execute(
            "SELECT recording_id, masked_text FROM transcripts WHERE tenant_id = 'acme'"
            " ORDER BY recording_id"
        ).fetchall()
        == acme_before
    )
    assert (
        admin_conn.execute(
            "SELECT recording_id, raw_start, raw_end, masked_start, masked_end FROM pii_entities"
            " WHERE tenant_id = 'acme' ORDER BY recording_id, raw_start"
        ).fetchall()
        == acme_entities
    )


# ---------------------------------------------------------------------------------------------
# the delete path stays inside RLS (a grant or a definer function: both must hold these)


def _try(app: Conn, tenant: str, statement: LiteralString) -> None:
    with contextlib.suppress(errors.InsufficientPrivilege), tenant_tx(app, tenant) as tx:
        tx.execute(statement)


def test_pii_entities_delete_never_reaches_another_tenant(admin_conn: Conn, app_conn: Conn) -> None:
    demo = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", demo)
    insert_entity(admin_conn, "demo", demo)

    _try(app_conn, "acme", "DELETE FROM pii_entities")
    _try(app_conn, "acme", "DELETE FROM pii_entities WHERE tenant_id = 'demo'")
    with contextlib.suppress(errors.InsufficientPrivilege):
        app_conn.execute("DELETE FROM pii_entities")  # no tenant context at all

    assert scalar(admin_conn, "SELECT count(*) FROM pii_entities WHERE tenant_id = 'demo'") == 1


def test_app_still_cannot_update_entities_or_delete_transcripts(
    admin_conn: Conn, app_conn: Conn
) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", recording)
    insert_entity(admin_conn, "demo", recording)

    denied: tuple[LiteralString, ...] = (
        "UPDATE pii_entities SET raw_end = 9",
        "DELETE FROM transcripts",
    )
    for statement in denied:
        with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "demo") as tx:
            tx.execute(statement)
    assert column(admin_conn, "SELECT raw_end FROM pii_entities") == [4]


# ---------------------------------------------------------------------------------------------
# seed (L14) and its version


def test_seed_checks_its_masked_text_with_verify_masked(
    admin_conn: Conn, app_conn: Conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    leaky = "tel 0532 123 45 67"
    result = MaskedTranscript(leaky, (MaskedSegment(0.0, 20.0, leaky),), ())
    monkeypatch.setattr("voxrelay.seed.mask_source", lambda _source, _names, **_kw: result)

    with pytest.raises(MaskIncomplete):
        seed_acme(app_conn, fixed_cipher())

    assert scalar(admin_conn, "SELECT count(*) FROM transcripts") == 0


def test_seeded_transcripts_carry_the_current_masker_version(
    admin_conn: Conn, app_conn: Conn
) -> None:
    """Not spelled out in the brief: a seeded row left at NULL would be stale for ever."""
    seed_acme(app_conn, fixed_cipher())

    versions = column(admin_conn, "SELECT masker_version FROM transcripts WHERE tenant_id = 'acme'")

    assert versions == [current_masker_version()] * ACME_TRANSCRIPTS
