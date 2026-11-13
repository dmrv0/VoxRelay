"""Task 7.1: what `voxrelay_api` may read after migration 0014 (column grants, RLS, SELECT only).

The privilege tests read the catalog with `has_column_privilege`, so a table-level grant and a
column-level grant are judged the same way: by what the role can actually do.
"""

from typing import LiteralString

import pytest
from psycopg import errors

from tests.integration.extract_fixtures import insert_complaint
from tests.integration.meetings_fixtures import insert_meeting, seed_extraction
from tests.integration.meta import public_tables
from tests.integration.queue_fixtures import insert_job
from tests.integration.sqlutil import Conn, column, insert_recording, scalar
from tests.integration.transcribe_fixtures import insert_transcript
from voxrelay.db.tenancy import tenant_tx

pytestmark = pytest.mark.db

ROLE = "voxrelay_api"
JOBS_COLUMNS = frozenset(
    {
        "tenant_id",
        "recording_id",
        "step",
        "state",
        "attempts",
        "rate_limited_waits",
        "last_error_class",
        "last_error_code",
        "next_run_at",
        "updated_at",
    }
)
MEETINGS_COLUMNS = frozenset(
    {
        "tenant_id",
        "recording_id",
        "requested_kind",
        "requested_start",
        "requested_end",
        "requested_phrase",
        "note",
        "status",
        "booked_slot_start",
        "crm_booking_id",
        "follow_up_reason",
        "updated_at",
    }
)
COMPLAINTS_COLUMNS = frozenset(
    {
        "tenant_id",
        "recording_id",
        "summary",
        "status",
        "crm_complaint_id",
        "created_at",
        "updated_at",
    }
)
EXPECTED_READABLE = {
    "jobs": JOBS_COLUMNS,
    "meetings": MEETINGS_COLUMNS,
    "complaints": COMPLAINTS_COLUMNS,
}
NO_ACCESS = ("extractions", "crm_actions", "job_events", "pii_entities", "api_keys", "rate_limits")
RAW_COLUMNS = ("raw_ciphertext", "raw_nonce", "key_id")
TABLE_WRITE_PRIVILEGES = ("DELETE", "TRUNCATE", "TRIGGER")
COLUMN_WRITE_PRIVILEGES = ("INSERT", "UPDATE", "REFERENCES")

_READABLE_COLUMNS_SQL = """
SELECT a.attname
FROM pg_attribute AS a
WHERE a.attrelid = ('public.' || quote_ident(%s))::regclass
  AND a.attnum > 0 AND NOT a.attisdropped
  AND has_column_privilege(%s, a.attrelid, a.attnum, 'SELECT')
"""


def _readable(admin: Conn, table: str) -> set[str]:
    return {str(name) for name in column(admin, _READABLE_COLUMNS_SQL, (table, ROLE))}


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("SELECT raw_ciphertext FROM transcripts", id="raw_ciphertext"),
        pytest.param("SELECT raw_nonce FROM transcripts", id="raw_nonce"),
        pytest.param("SELECT key_id FROM transcripts", id="key_id"),
        pytest.param("SELECT * FROM transcripts", id="star"),
        pytest.param("SELECT t.raw_ciphertext FROM transcripts AS t", id="aliased"),
        pytest.param("SELECT length(raw_ciphertext) FROM transcripts", id="function-of-raw"),
        pytest.param("SELECT count(raw_nonce) FROM transcripts", id="aggregate-of-raw"),
        pytest.param("SELECT 1 FROM transcripts WHERE key_id = 'k1'", id="filter-on-key-id"),
    ],
)
def test_api_cannot_read_raw_transcript(
    admin_conn: Conn, api_conn: Conn, statement: LiteralString
) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", recording)

    with pytest.raises(errors.InsufficientPrivilege), tenant_tx(api_conn, "demo") as tx:
        tx.execute(statement)


def test_api_can_read_the_masked_transcript_columns(admin_conn: Conn, api_conn: Conn) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    insert_transcript(admin_conn, "demo", recording)

    with tenant_tx(api_conn, "demo") as tx:
        row = tx.execute(
            "SELECT provider, model, language, duration_s, masked_text, segments_masked,"
            " masked_at FROM transcripts"
        ).fetchone()

    assert row is not None
    assert not set(RAW_COLUMNS) & _readable(admin_conn, "transcripts")


def test_api_column_grants_exact(admin_conn: Conn) -> None:
    for table, expected in EXPECTED_READABLE.items():
        assert _readable(admin_conn, table) == expected, table
    for table in NO_ACCESS:
        assert _readable(admin_conn, table) == set(), table
        assert not scalar(
            admin_conn, "SELECT has_any_column_privilege(%s, %s, 'SELECT')", (ROLE, table)
        )
        assert not scalar(admin_conn, "SELECT has_table_privilege(%s, %s, 'SELECT')", (ROLE, table))


def test_api_has_select_only_on_every_table(admin_conn: Conn) -> None:
    tables = public_tables(admin_conn)
    assert {"jobs", "meetings", "complaints", "transcripts", "recordings"} <= set(tables)

    for table in tables:
        for privilege in TABLE_WRITE_PRIVILEGES:
            assert not scalar(
                admin_conn, "SELECT has_table_privilege(%s, %s, %s)", (ROLE, table, privilege)
            ), (table, privilege)
        for privilege in COLUMN_WRITE_PRIVILEGES:
            assert not scalar(
                admin_conn, "SELECT has_any_column_privilege(%s, %s, %s)", (ROLE, table, privilege)
            ), (table, privilege)


def test_api_never_sees_lease_or_bookkeeping_columns(admin_conn: Conn) -> None:
    assert not {"id", "lease_token", "lease_until", "locked_by", "last_error_message"} & _readable(
        admin_conn, "jobs"
    )
    assert not {"tried_slots", "created_at"} & _readable(admin_conn, "meetings")


def test_api_rls_without_context_sees_nothing(admin_conn: Conn, api_conn: Conn) -> None:
    recording = seed_extraction(admin_conn, "demo", "call_001")
    insert_meeting(admin_conn, "demo", recording)
    insert_complaint(admin_conn, "demo", recording)
    insert_job(admin_conn, "demo", recording)

    for table in ("jobs", "meetings", "complaints"):
        assert api_conn.execute(f"SELECT tenant_id FROM {table}").fetchall() == [], table  # noqa: S608
        with tenant_tx(api_conn, "acme") as tx:
            assert tx.execute(f"SELECT tenant_id FROM {table}").fetchall() == [], table  # noqa: S608
        with tenant_tx(api_conn, "demo") as tx:
            rows = tx.execute(f"SELECT tenant_id FROM {table}").fetchall()  # noqa: S608
        assert rows == [("demo",)], table
