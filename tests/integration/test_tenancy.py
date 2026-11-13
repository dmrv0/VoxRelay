"""Task 1.2: `tenant_tx` semantics (SET LOCAL scope, rollback, validation, no nesting)."""

from typing import cast
from unittest.mock import MagicMock

import psycopg
import pytest
from psycopg.pq import TransactionStatus
from psycopg.rows import TupleRow

from tests.integration.sqlutil import Conn, column, count_recordings, insert_recording, scalar
from voxrelay.db.tenancy import TenantContextError, tenant_tx

pytestmark = pytest.mark.db

CURRENT_SETTING = "SELECT current_setting('app.tenant_id', true)"
INSERT_RECORDING = (
    "INSERT INTO recordings (tenant_id, external_id, file_path, recorded_at, language, channel)"
    " VALUES ('demo', 'r1', 'seed/r1.wav', now(), 'tr', 'phone')"
)
INVALID_TENANT_IDS = ["", "ACME", "a'; drop", "x" * 64, "acme\n", " acme", "1acme"]


class _Boom(Exception):
    """Raised inside a tenant transaction to prove rollback."""


def test_tenant_tx_sets_local_setting(app_conn: Conn) -> None:
    with tenant_tx(app_conn, "acme") as conn:
        assert scalar(conn, CURRENT_SETTING) == "acme"

    assert scalar(app_conn, CURRENT_SETTING) == ""


def test_tenant_tx_rolls_back_on_exception(admin_conn: Conn, app_conn: Conn) -> None:
    with pytest.raises(_Boom), tenant_tx(app_conn, "demo") as conn:
        conn.execute(INSERT_RECORDING)
        raise _Boom

    assert count_recordings(admin_conn) == 0


def test_tenant_tx_commits_on_success(admin_conn: Conn, app_conn: Conn) -> None:
    with tenant_tx(app_conn, "demo") as conn:
        conn.execute(INSERT_RECORDING)

    assert column(admin_conn, "SELECT external_id FROM recordings") == ["r1"]


@pytest.mark.parametrize("tenant_id", INVALID_TENANT_IDS)
def test_tenant_tx_rejects_invalid_tenant_id(app_conn: Conn, tenant_id: str) -> None:
    with pytest.raises(ValueError), tenant_tx(app_conn, tenant_id):
        pytest.fail("tenant_tx must not yield for an invalid tenant id")


@pytest.mark.parametrize("tenant_id", INVALID_TENANT_IDS)
def test_tenant_tx_invalid_id_issues_no_sql(tenant_id: str) -> None:
    fake = MagicMock(spec=psycopg.Connection)
    fake.info.transaction_status = TransactionStatus.IDLE
    conn = cast("psycopg.Connection[TupleRow]", fake)

    with pytest.raises(ValueError), tenant_tx(conn, tenant_id):
        pytest.fail("tenant_tx must not yield for an invalid tenant id")

    assert not fake.execute.called
    assert not fake.cursor.called
    assert not fake.transaction.called


def test_tenant_tx_rejects_open_transaction(app_conn: Conn) -> None:
    with app_conn.transaction(), pytest.raises(TenantContextError), tenant_tx(app_conn, "acme"):
        pytest.fail("tenant_tx must not nest inside an open transaction")


def test_tenant_tx_does_not_leak_between_contexts(admin_conn: Conn, app_conn: Conn) -> None:
    insert_recording(admin_conn, "demo", "x1")
    insert_recording(admin_conn, "acme", "x2")

    with tenant_tx(app_conn, "acme") as conn:
        assert column(conn, "SELECT external_id FROM recordings") == ["x2"]
    with tenant_tx(app_conn, "demo") as conn:
        assert column(conn, "SELECT external_id FROM recordings") == ["x1"]
    assert count_recordings(app_conn) == 0
