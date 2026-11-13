"""Task 2.1 (builder): `require_open_tx` against a fake connection (no database)."""

from typing import cast
from unittest.mock import MagicMock

import psycopg
import pytest
from psycopg.pq import TransactionStatus
from psycopg.rows import TupleRow

from voxrelay.db.tenancy import TenantContextError, require_open_tx


def _conn(status: TransactionStatus) -> psycopg.Connection[TupleRow]:
    fake = MagicMock(spec=psycopg.Connection)
    fake.info.transaction_status = status
    return cast("psycopg.Connection[TupleRow]", fake)


def test_an_open_transaction_is_accepted() -> None:
    require_open_tx(_conn(TransactionStatus.INTRANS))


@pytest.mark.parametrize(
    "status", [TransactionStatus.IDLE, TransactionStatus.INERROR, TransactionStatus.UNKNOWN]
)
def test_anything_but_an_open_transaction_is_refused(status: TransactionStatus) -> None:
    with pytest.raises(TenantContextError, match="open transaction"):
        require_open_tx(_conn(status))
