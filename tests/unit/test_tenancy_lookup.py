"""Task 1.2 (builder): tenant_for_key_hash against a fake connection (no database)."""

from typing import cast
from unittest.mock import MagicMock

import psycopg
import pytest
from psycopg.rows import TupleRow

from voxrelay.db.tenancy import TenantContextError, tenant_for_key_hash

KEY_HASH = b"\x01" * 32


def _conn(row: tuple[object, ...] | None) -> psycopg.Connection[TupleRow]:
    fake = MagicMock(spec=psycopg.Connection)
    fake.execute.return_value.fetchone.return_value = row
    return cast("psycopg.Connection[TupleRow]", fake)


def test_returns_the_tenant_id_of_the_row() -> None:
    assert tenant_for_key_hash(_conn(("acme",)), KEY_HASH) == "acme"


def test_returns_none_when_the_function_yields_null() -> None:
    assert tenant_for_key_hash(_conn((None,)), KEY_HASH) is None


def test_a_missing_row_is_an_error_not_an_unknown_key() -> None:
    with pytest.raises(TenantContextError):
        tenant_for_key_hash(_conn(None), KEY_HASH)
