"""Connection factory. Every connection is autocommit: transactions are always explicit."""

import psycopg
from psycopg.rows import TupleRow

CONNECT_TIMEOUT_S = 15


def connect(dsn: str) -> psycopg.Connection[TupleRow]:
    """Open an autocommit connection. Callers own it (use `with` to close it)."""
    return psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S)
