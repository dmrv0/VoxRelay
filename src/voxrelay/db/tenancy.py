"""Tenant-scoped transactions: the only way runtime code sets the RLS tenant context.

`tenant_tx` opens a transaction and sets `app.tenant_id` with `set_config(..., true)`, so the
setting is local to that transaction and is gone (reads as an empty string) when it ends. Every
policy compares `tenant_id` with `NULLIF(current_setting('app.tenant_id', true), '')`, so code that
forgets the context sees no rows. Exception messages never contain the offending value.
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

import psycopg
from psycopg.pq import TransactionStatus
from psycopg.rows import TupleRow

# `\Z`, not `$`: Python's `$` also matches before a trailing newline.
TENANT_ID_RE: Final = re.compile(r"^[a-z][a-z0-9_-]{0,62}\Z")


class TenantContextError(Exception):
    """`tenant_tx` was used where a tenant context cannot be established safely."""


@contextmanager
def tenant_tx(
    conn: psycopg.Connection[TupleRow], tenant_id: str
) -> Iterator[psycopg.Connection[TupleRow]]:
    """Run a transaction whose RLS context is `tenant_id`; commit on success, else roll back.

    Raises `ValueError` for a malformed tenant id (before any SQL) and `TenantContextError` if
    `conn` already has a transaction open (a nested context could silently change tenants).
    """
    if TENANT_ID_RE.match(tenant_id) is None:
        raise ValueError("invalid tenant id")
    if conn.info.transaction_status is not TransactionStatus.IDLE:
        raise TenantContextError("tenant_tx needs a connection with no open transaction")
    with conn.transaction():
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (tenant_id,))
        yield conn


def require_open_tx(conn: psycopg.Connection[TupleRow]) -> None:
    """Raise `TenantContextError` unless `conn` is inside an open (healthy) transaction.

    For writes that must join the caller's transaction (typically a `tenant_tx`): run on an idle
    connection they would silently commit on their own, apart from the step output they guard.
    """
    if conn.info.transaction_status is not TransactionStatus.INTRANS:
        raise TenantContextError("an open transaction is required")


def tenant_exists(conn: psycopg.Connection[TupleRow], tenant_id: str) -> bool:
    """True if `tenant_id` is a known tenant. Raises `ValueError` for a malformed id.

    `tenants` has forced RLS, so a tenant can only see its own row: asking from inside the
    tenant's own context answers exactly "does this tenant exist?" and nothing about others.
    """
    with tenant_tx(conn, tenant_id) as scoped:
        row = scoped.execute("SELECT 1 FROM tenants WHERE id = %s", (tenant_id,)).fetchone()
    return row is not None


def tenant_for_key_hash(conn: psycopg.Connection[TupleRow], key_hash: bytes) -> str | None:
    """Resolve an API-key hash to its tenant id via the SECURITY DEFINER lookup, else `None`.

    Callable without a tenant context (that is the point: the tenant is not known yet).
    Revoked and unknown keys both give `None`.
    """
    row = conn.execute("SELECT public.authenticate_api_key(%s)", (key_hash,)).fetchone()
    if row is None:  # a SELECT of a function call yields exactly one row; fail closed otherwise
        raise TenantContextError("api key lookup returned no row")
    tenant: str | None = row[0]  # the function returns text: a tenant id or NULL
    return tenant
