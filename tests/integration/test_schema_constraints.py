"""Task 1.2: the column constraints promised by the brief's schema section."""

from typing import Any

import pytest
from psycopg import errors

from tests.integration.sqlutil import SYNTHETIC_RECORDED_AT, Conn, insert_recording

pytestmark = pytest.mark.db

VALID_SHA = "a" * 64
INSERT_REC = (
    "INSERT INTO recordings (tenant_id, external_id, file_path, audio_sha256, size_bytes,"
    " recorded_at, language, channel) VALUES (%s, %s, 'seed/x.wav', %s, %s, %s, 'tr', 'phone')"
)
INSERT_KEY = "INSERT INTO api_keys (tenant_id, key_hash, prefix) VALUES (%s, %s, 'vxr_synth')"
KEY_BYTES = 32


def _rec_params(sha: str | None, size: int | None, tenant: str = "demo") -> tuple[Any, ...]:
    return (tenant, "c1", sha, size, SYNTHETIC_RECORDED_AT)


@pytest.mark.parametrize(
    ("sha", "size"),
    [
        ("A" * 64, 1),  # upper-case hex
        ("a" * 63, 1),  # too short
        ("g" * 64, 1),  # not hex
        (VALID_SHA, None),  # hash without size
        (None, 1),  # size without hash
        (VALID_SHA, -1),  # negative size
    ],
)
def test_recordings_reject_bad_integrity_facts(
    admin_conn: Conn, sha: str | None, size: int | None
) -> None:
    with pytest.raises(errors.CheckViolation):
        admin_conn.execute(INSERT_REC, _rec_params(sha, size))


def test_recordings_accept_hash_with_size_and_neither(admin_conn: Conn) -> None:
    admin_conn.execute(INSERT_REC, _rec_params(VALID_SHA, 0))
    admin_conn.execute(INSERT_REC, ("demo", "c2", None, None, SYNTHETIC_RECORDED_AT))


def test_recordings_external_id_unique_per_tenant(admin_conn: Conn) -> None:
    insert_recording(admin_conn, "demo", "dup")
    insert_recording(admin_conn, "acme", "dup")

    with pytest.raises(errors.UniqueViolation):
        insert_recording(admin_conn, "demo", "dup")


def test_recordings_require_a_known_tenant(admin_conn: Conn) -> None:
    with pytest.raises(errors.ForeignKeyViolation):
        insert_recording(admin_conn, "ghost", "x1")


@pytest.mark.parametrize("tenant_id", ["ACME", "1acme", "", "a b", "acme\n"])
def test_tenants_reject_invalid_ids(admin_conn: Conn, tenant_id: str) -> None:
    with pytest.raises(errors.CheckViolation):
        admin_conn.execute("INSERT INTO tenants (id, name) VALUES (%s, 'x')", (tenant_id,))


def test_seed_tenants_present(admin_conn: Conn) -> None:
    rows = admin_conn.execute("SELECT id, name FROM tenants ORDER BY id").fetchall()

    assert rows == [("acme", "Acme Test Tenant"), ("demo", "VoxRelay Call Center")]


def test_api_keys_require_32_byte_unique_hashes(admin_conn: Conn) -> None:
    with pytest.raises(errors.CheckViolation):
        admin_conn.execute(INSERT_KEY, ("acme", b"\x01" * (KEY_BYTES - 1)))

    admin_conn.execute(INSERT_KEY, ("acme", b"\x02" * KEY_BYTES))
    with pytest.raises(errors.UniqueViolation):
        admin_conn.execute(INSERT_KEY, ("demo", b"\x02" * KEY_BYTES))
    with pytest.raises(errors.ForeignKeyViolation):
        admin_conn.execute(INSERT_KEY, ("ghost", b"\x03" * KEY_BYTES))
