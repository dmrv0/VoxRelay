"""Task 1.3: `cli create-api-key` prints the key once and stores only its SHA-256."""

import hashlib
import re

import pytest

from tests.integration.probes import LogProbe, leaked
from tests.integration.sqlutil import Conn, scalar
from voxrelay.cli import main
from voxrelay.db.tenancy import tenant_for_key_hash

pytestmark = pytest.mark.db

KEY_RE = re.compile(r"^vxr_[A-Za-z0-9_-]{43}$")
EXIT_OK = 0
EXIT_USAGE = 2
PREFIX_LENGTH = 12
TWO_KEYS = 2
SECRET_START = 4  # "vxr_" is the public marker; the rest is the secret


def _create(capsys: pytest.CaptureFixture[str], tenant: str) -> tuple[int, str, str]:
    code = main(["create-api-key", tenant])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_create_api_key_prints_once_stores_hash(
    admin_conn: Conn, api_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _create(capsys, "acme")

    assert code == EXIT_OK
    assert len(out.splitlines()) == 1
    key = out.strip()
    assert KEY_RE.match(key)
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    rows = admin_conn.execute(
        "SELECT tenant_id, key_hash, prefix, row_to_json(k)::text FROM api_keys AS k"
    ).fetchall()
    assert len(rows) == 1
    tenant_id, stored_hash, prefix, as_json = rows[0]
    assert tenant_id == "acme"
    assert bytes(stored_hash) == digest
    assert prefix == key[:PREFIX_LENGTH]
    assert key[SECRET_START:] not in as_json
    assert tenant_for_key_hash(api_conn, digest) == "acme"


def test_create_api_key_never_logged(
    cli_env: str, capsys: pytest.CaptureFixture[str], log_probe: LogProbe
) -> None:
    code, out, err = _create(capsys, "acme")

    key = out.strip()
    assert code == EXIT_OK
    assert key
    assert leaked(log_probe.dump() + err, [key, key[SECRET_START:]]) == []
    assert log_probe.by_event("api_key.created")
    created = log_probe.by_event("api_key.created")[0]
    assert getattr(created, "tenant_id", None) == "acme"


def test_create_api_key_twice_gives_different_keys(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _, first, _ = _create(capsys, "acme")
    _, second, _ = _create(capsys, "acme")

    assert first.strip() != second.strip()
    assert scalar(admin_conn, "SELECT count(DISTINCT key_hash) FROM api_keys") == TWO_KEYS


@pytest.mark.parametrize("tenant", ["ghost", "ACME"])
def test_create_api_key_unknown_tenant(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str], tenant: str
) -> None:
    code, out, _ = _create(capsys, tenant)

    assert code == EXIT_USAGE
    assert out == ""
    assert scalar(admin_conn, "SELECT count(*) FROM api_keys") == 0
