"""Task 1.3 (builder): `tenant_exists` answers through the tenant's own RLS context."""

import pytest

from tests.integration.sqlutil import Conn, scalar
from voxrelay.db.tenancy import tenant_exists

pytestmark = pytest.mark.db


@pytest.mark.parametrize(
    ("tenant_id", "expected"), [("demo", True), ("acme", True), ("ghost", False)]
)
def test_tenant_exists(app_conn: Conn, api_conn: Conn, tenant_id: str, expected: bool) -> None:
    for conn in (app_conn, api_conn):
        assert tenant_exists(conn, tenant_id) is expected


def test_tenant_exists_leaves_no_tenant_context_behind(app_conn: Conn) -> None:
    assert tenant_exists(app_conn, "demo") is True

    assert scalar(app_conn, "SELECT current_setting('app.tenant_id', true)") == ""


@pytest.mark.parametrize("tenant_id", ["", "ACME", "acme\n"])
def test_tenant_exists_rejects_malformed_ids(app_conn: Conn, tenant_id: str) -> None:
    with pytest.raises(ValueError, match="invalid tenant id"):
        tenant_exists(app_conn, tenant_id)
