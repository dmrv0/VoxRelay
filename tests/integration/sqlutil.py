"""Small query helpers for integration tests (typed wrappers over psycopg)."""

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

import psycopg
from psycopg import sql
from psycopg.rows import TupleRow

Conn = psycopg.Connection[TupleRow]
Query = str | bytes | sql.SQL | sql.Composed

SYNTHETIC_RECORDED_AT = datetime.fromisoformat("2027-03-05T08:55:00+03:00")


def scalar(conn: Conn, query: Query, params: Sequence[Any] | None = None) -> Any:
    """Return the first column of the single row `query` yields."""
    row = conn.execute(query, params).fetchone()
    assert row is not None, "query returned no row"
    return row[0]


def column(conn: Conn, query: Query, params: Sequence[Any] | None = None) -> list[Any]:
    """Return the first column of every row `query` yields."""
    return [row[0] for row in conn.execute(query, params).fetchall()]


def insert_recording(conn: Conn, tenant_id: str, external_id: str) -> UUID:
    """Insert a synthetic recording row (use an admin connection) and return its id."""
    new_id = scalar(
        conn,
        "INSERT INTO recordings (tenant_id, external_id, file_path, recorded_at, language,"
        " channel) VALUES (%s, %s, %s, %s, 'tr', 'phone') RETURNING id",
        (tenant_id, external_id, f"seed/{external_id}.wav", SYNTHETIC_RECORDED_AT),
    )
    assert isinstance(new_id, UUID)
    return new_id


def count_recordings(conn: Conn) -> int:
    """Count visible recordings (RLS applies to non-superuser connections)."""
    value = scalar(conn, "SELECT count(*) FROM recordings")
    assert isinstance(value, int)
    return value
