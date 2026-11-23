"""Task 4.2: the `pii_entities` table and the new `transcripts` constraints / grants."""

from typing import Any, LiteralString

import psycopg
import pytest
from psycopg import errors

from tests.integration.meta import (
    find_fks_missing_tenant_id,
    find_unprotected_tables,
    tenant_tables,
)
from tests.integration.pii_fixtures import insert_entity
from tests.integration.sqlutil import Conn, column, insert_recording, scalar
from tests.integration.transcribe_fixtures import insert_transcript
from voxrelay.db.tenancy import tenant_tx

pytestmark = pytest.mark.db

EXPECTED_COLUMNS = {
    "tenant_id",
    "id",
    "recording_id",
    "type",
    "detector",
    "raw_start",
    "raw_end",
    "masked_start",
    "masked_end",
    "created_at",
}


def _recording_with_transcript(
    admin: Conn, tenant: str = "demo", external: str = "call_001"
) -> Any:
    recording = insert_recording(admin, tenant, external)
    insert_transcript(admin, tenant, recording)
    return recording


def test_pii_entities_table_protected(admin_conn: Conn) -> None:
    assert "pii_entities" in tenant_tables(admin_conn)
    assert find_unprotected_tables(admin_conn) == []
    assert find_fks_missing_tenant_id(admin_conn) == []


def test_pii_entities_has_no_value_column(admin_conn: Conn) -> None:
    columns = column(
        admin_conn,
        "SELECT column_name FROM information_schema.columns"
        " WHERE table_schema = 'public' AND table_name = 'pii_entities'",
    )

    assert set(columns) == EXPECTED_COLUMNS


@pytest.mark.parametrize(
    ("override", "error"),
    [
        pytest.param({"raw_start": 5, "raw_end": 5}, errors.CheckViolation, id="empty-raw-range"),
        pytest.param({"raw_start": 5, "raw_end": 4}, errors.CheckViolation, id="reversed-raw"),
        pytest.param(
            {"masked_start": 7, "masked_end": 7}, errors.CheckViolation, id="empty-masked-range"
        ),
        pytest.param(
            {"masked_start": 7, "masked_end": 6}, errors.CheckViolation, id="reversed-masked"
        ),
        pytest.param({"raw_start": -1}, errors.CheckViolation, id="negative-raw-start"),
        pytest.param({"masked_start": -1}, errors.CheckViolation, id="negative-masked-start"),
        pytest.param({"type": "PASSPORT"}, psycopg.Error, id="unknown-type"),
        pytest.param({"detector": "guess"}, psycopg.Error, id="unknown-detector"),
    ],
)
def test_pii_entities_constraints(
    admin_conn: Conn, override: dict[str, Any], error: type[psycopg.Error]
) -> None:
    recording = _recording_with_transcript(admin_conn)

    with pytest.raises(error):
        insert_entity(admin_conn, "demo", recording, **override)

    assert scalar(admin_conn, "SELECT count(*) FROM pii_entities") == 0


def test_pii_entities_accepts_every_documented_type_and_detector(admin_conn: Conn) -> None:
    recording = _recording_with_transcript(admin_conn)
    # Task 4.4 (migration 0007) adds PLATE, DOB and ADDRESS, the English pack (0015) SSN, NINO and
    # POSTCODE; the detectors are unchanged.
    types = [
        *("NAME", "PHONE", "EMAIL", "TCKN", "CARD", "IBAN", "NUMBER", "PLATE", "DOB", "ADDRESS"),
        *("SSN", "NINO", "POSTCODE"),
    ]
    detectors = ["tckn_checksum", "luhn", "iban_mod97", "regex", "context", "llm", "pattern"]

    for index, kind in enumerate(types):
        insert_entity(
            admin_conn,
            "demo",
            recording,
            type=kind,
            detector=detectors[index % len(detectors)],
            raw_start=index * 10,
            raw_end=index * 10 + 4,
        )

    assert scalar(admin_conn, "SELECT count(*) FROM pii_entities") == len(types)


def test_pii_entities_unique_per_recording_and_start(admin_conn: Conn) -> None:
    recording = _recording_with_transcript(admin_conn)
    insert_entity(admin_conn, "demo", recording)

    with pytest.raises(errors.UniqueViolation):
        insert_entity(admin_conn, "demo", recording)


def test_cross_tenant_fk_rejected_for_pii_entities(admin_conn: Conn) -> None:
    demo_recording = _recording_with_transcript(admin_conn)

    with pytest.raises(errors.ForeignKeyViolation):
        insert_entity(admin_conn, "acme", demo_recording)


def test_pii_entities_need_a_transcript(admin_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")

    with pytest.raises(errors.ForeignKeyViolation):
        insert_entity(admin_conn, "demo", recording)


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(
            "UPDATE transcripts SET segments_masked = '[]'::jsonb", id="segments-without-text"
        ),
        pytest.param(
            "UPDATE transcripts SET masked_text = 'x', masked_at = now()",
            id="text-without-segments",
        ),
        pytest.param(
            "UPDATE transcripts SET masked_text = 'x', masked_at = now(),"
            " segments_masked = '{}'::jsonb",
            id="segments-not-an-array",
        ),
    ],
)
def test_transcripts_mask_constraints(admin_conn: Conn, statement: LiteralString) -> None:
    _recording_with_transcript(admin_conn)

    with pytest.raises(errors.CheckViolation):
        admin_conn.execute(statement)

    assert scalar(admin_conn, "SELECT count(*) FROM transcripts WHERE masked_text IS NOT NULL") == 0


def test_transcripts_accept_a_consistent_mask(admin_conn: Conn) -> None:
    _recording_with_transcript(admin_conn)

    admin_conn.execute(
        "UPDATE transcripts SET masked_text = '', masked_at = now(), segments_masked = '[]'::jsonb"
    )

    assert scalar(admin_conn, "SELECT count(*) FROM transcripts WHERE masked_text = ''") == 1


def test_pii_entities_rls_isolation(admin_conn: Conn, app_conn: Conn) -> None:
    demo = _recording_with_transcript(admin_conn, "demo")
    acme = _recording_with_transcript(admin_conn, "acme")
    insert_entity(admin_conn, "demo", demo)
    insert_entity(admin_conn, "acme", acme)

    with tenant_tx(app_conn, "acme") as tx:
        rows = tx.execute("SELECT tenant_id, recording_id FROM pii_entities").fetchall()
    assert rows == [("acme", acme)]
    with tenant_tx(app_conn, "demo") as tx:
        rows = tx.execute("SELECT tenant_id, recording_id FROM pii_entities").fetchall()
    assert rows == [("demo", demo)]
    assert scalar(app_conn, "SELECT count(*) FROM pii_entities") == 0  # no tenant context
    with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "acme") as tx:
        tx.execute(
            "INSERT INTO pii_entities (tenant_id, recording_id, type, detector, raw_start,"
            " raw_end, masked_start, masked_end)"
            " VALUES ('demo', %s, 'NAME', 'llm', 20, 24, 20, 26)",
            (demo,),
        )


def test_app_may_insert_entities_for_its_own_tenant(admin_conn: Conn, app_conn: Conn) -> None:
    demo = _recording_with_transcript(admin_conn, "demo")

    with tenant_tx(app_conn, "demo") as tx:
        tx.execute(
            "INSERT INTO pii_entities (tenant_id, recording_id, type, detector, raw_start,"
            " raw_end, masked_start, masked_end)"
            " VALUES ('demo', %s, 'NAME', 'llm', 0, 4, 0, 6)",
            (demo,),
        )

    assert scalar(admin_conn, "SELECT count(*) FROM pii_entities") == 1


def test_mask_privileges(admin_conn: Conn, app_conn: Conn, api_conn: Conn) -> None:
    recording = _recording_with_transcript(admin_conn)
    insert_entity(admin_conn, "demo", recording)

    app_denied: tuple[LiteralString, ...] = (
        "UPDATE transcripts SET raw_ciphertext = '\\x00'::bytea",
        "UPDATE transcripts SET provider = 'fake'",
        "UPDATE pii_entities SET raw_end = 9",
    )  # Task 4.4 (M7): DELETE moved to `test_mask_version.py` (the re-mask path may delete)
    for statement in app_denied:
        with pytest.raises(errors.InsufficientPrivilege), tenant_tx(app_conn, "demo") as tx:
            tx.execute(statement)
    with pytest.raises(errors.InsufficientPrivilege), tenant_tx(api_conn, "demo") as tx:
        tx.execute("SELECT * FROM pii_entities")
    with tenant_tx(app_conn, "demo") as tx:
        tx.execute(
            "UPDATE transcripts SET masked_text = 'x', segments_masked = '[]'::jsonb,"
            " masked_at = now()"
        )
    assert scalar(admin_conn, "SELECT masked_text FROM transcripts") == "x"
