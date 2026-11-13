"""Task 1.3 (builder): ingest and API-key edge cases against Postgres."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import psycopg
import pytest

from tests.blocking import call_within
from tests.integration.probes import LogProbe
from tests.integration.sqlutil import Conn, column, count_recordings, scalar
from tests.support import (
    MANIFEST_PATH,
    SAMPLE_COUNT,
    VOXRELAY_TENANT,
    manifest_entry,
    write_audio,
    write_manifest,
)
from voxrelay import ingest as ingest_module
from voxrelay.apikeys import ApiKeyError, create_api_key
from voxrelay.cli import main
from voxrelay.config import Settings
from voxrelay.db.tenancy import tenant_tx
from voxrelay.ingest import (
    FileFacts,
    IngestError,
    IngestResult,
    ManifestRecording,
    ingest_manifest,
    load_manifest,
    upsert_recording,
)

pytestmark = pytest.mark.db

ACME_TENANT = {"id": "acme", "name": "Acme Test Tenant"}
GHOST_TENANT = {"id": "ghost", "name": "Ghost Tenant"}
RECORDED_AT = datetime.fromisoformat("2027-03-05T08:55:00+03:00")
HASH_A = "a" * 64
HASH_B = "b" * 64
DEADLINE_S = 10
EXIT_REJECTED = 2


def _recording(external_id: str = "call_a", tenant_id: str = "demo") -> ManifestRecording:
    return ManifestRecording(
        id=external_id,
        tenant_id=tenant_id,
        file=f"recordings/{external_id}.wav",
        language="tr",
        channel="phone",
        recorded_at=RECORDED_AT,
    )


def test_upsert_returns_the_same_id_and_never_updates(app_conn: Conn) -> None:
    rec = _recording()

    first_id, first_new = upsert_recording(app_conn, "demo", rec, FileFacts(HASH_A, 10))
    second_id, second_new = upsert_recording(app_conn, "demo", rec, FileFacts(HASH_B, 99))

    assert (first_new, second_new) == (True, False)
    assert first_id == second_id
    with tenant_tx(app_conn, "demo") as conn:
        row = conn.execute("SELECT audio_sha256, size_bytes FROM recordings").fetchone()
    assert row == (HASH_A, 10)


def test_upsert_refuses_a_recording_of_another_tenant(admin_conn: Conn, app_conn: Conn) -> None:
    with pytest.raises(ValueError, match="another tenant"):
        upsert_recording(app_conn, "demo", _recording(tenant_id="acme"), FileFacts(None, None))

    assert count_recordings(admin_conn) == 0


def test_same_external_id_in_two_tenants_gives_two_rows(
    admin_conn: Conn, app_conn: Conn, tmp_path: Path
) -> None:
    write_audio(tmp_path / "recordings" / "call_a.wav")
    entries = [manifest_entry("call_a"), manifest_entry("call_a", tenant_id="acme")]
    manifest = load_manifest(
        write_manifest(tmp_path / "manifest.json", entries, [VOXRELAY_TENANT, ACME_TENANT])
    )

    result = ingest_manifest(app_conn, manifest, tmp_path)

    assert result == IngestResult(inserted=2, existing=0)
    rows = admin_conn.execute("SELECT tenant_id, external_id FROM recordings ORDER BY 1").fetchall()
    assert rows == [("acme", "call_a"), ("demo", "call_a")]


def test_a_tenant_used_but_not_declared_is_still_checked(
    admin_conn: Conn, app_conn: Conn, tmp_path: Path, log_probe: LogProbe
) -> None:
    write_audio(tmp_path / "recordings" / "call_a.wav")
    entries = [manifest_entry("call_a"), manifest_entry("call_b", tenant_id="ghost")]
    manifest = load_manifest(write_manifest(tmp_path / "manifest.json", entries))

    with pytest.raises(IngestError) as excinfo:
        ingest_manifest(app_conn, manifest, tmp_path)

    assert excinfo.value.code == "unknown_tenant"
    assert str(excinfo.value) == "unknown_tenant: ghost"
    assert count_recordings(admin_conn) == 0
    assert log_probe.by_event("ingest.recording_inserted") == []


def test_a_declared_tenant_without_recordings_is_still_checked(
    admin_conn: Conn, app_conn: Conn, tmp_path: Path
) -> None:
    write_audio(tmp_path / "recordings" / "call_a.wav")
    manifest = load_manifest(
        write_manifest(
            tmp_path / "manifest.json", [manifest_entry("call_a")], [VOXRELAY_TENANT, GHOST_TENANT]
        )
    )

    with pytest.raises(IngestError) as excinfo:
        ingest_manifest(app_conn, manifest, tmp_path)

    assert excinfo.value.code == "unknown_tenant"
    assert count_recordings(admin_conn) == 0


def test_unsafe_path_is_rejected_before_any_row_is_written(
    admin_conn: Conn, app_conn: Conn, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    write_audio(base / "recordings" / "call_a.wav")
    entries = [manifest_entry("call_a"), manifest_entry("call_b", file="../recordings/call_b.wav")]
    manifest = load_manifest(write_manifest(base / "manifest.json", entries))

    with pytest.raises(IngestError) as excinfo:
        ingest_manifest(app_conn, manifest, base)

    assert excinfo.value.code == "unsafe_path"
    assert str(excinfo.value) == "unsafe_path: recordings.1.file"
    assert count_recordings(admin_conn) == 0


def test_a_symlink_swapped_in_after_planning_is_not_followed(
    admin_conn: Conn, app_conn: Conn, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = b"bytes-that-must-never-be-hashed"
    outside = tmp_path / "outside.wav"
    outside.write_bytes(secret)
    base = tmp_path / "base"
    write_audio(base / "recordings" / "call_a.wav")
    (base / "recordings" / "call_b.wav").symlink_to(outside)
    entries = [manifest_entry("call_a"), manifest_entry("call_b")]
    manifest = load_manifest(write_manifest(base / "manifest.json", entries))

    def planned_before_the_swap(base_dir: Path, file: str) -> Path:
        # What planning would have returned for a regular file; the symlink appears afterwards.
        return base_dir.resolve() / file

    monkeypatch.setattr(ingest_module, "resolve_audio_path", planned_before_the_swap)

    with pytest.raises(IngestError) as excinfo:
        ingest_manifest(app_conn, manifest, base)

    assert str(excinfo.value) == "unsafe_path: recordings.1.file"
    stored = column(admin_conn, "SELECT external_id FROM recordings")
    assert "call_b" not in stored
    assert hashlib.sha256(secret).hexdigest() not in column(
        admin_conn, "SELECT coalesce(audio_sha256, '') FROM recordings"
    )


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX named pipes")
def test_a_named_pipe_as_audio_does_not_block_and_keeps_a_null_hash_row(
    admin_conn: Conn, app_conn: Conn, tmp_path: Path, log_probe: LogProbe
) -> None:
    (tmp_path / "recordings").mkdir()
    os.mkfifo(tmp_path / "recordings" / "call_a.wav")
    manifest = load_manifest(write_manifest(tmp_path / "manifest.json", [manifest_entry("call_a")]))

    result = call_within(DEADLINE_S, lambda: ingest_manifest(app_conn, manifest, tmp_path))

    assert result == IngestResult(inserted=1, existing=0)
    row = admin_conn.execute("SELECT audio_sha256, size_bytes FROM recordings").fetchone()
    assert row == (None, None)
    warning = log_probe.by_event("ingest.audio_missing")[0]
    assert getattr(warning, "error_code", None) == "audio_missing"


def test_cli_prints_where_the_manifest_was_rejected(
    cli_env: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_audio(tmp_path / "recordings" / "call_a.wav")
    entries = [manifest_entry("call_a"), manifest_entry("call_b", file="/etc/passwd")]
    unsafe = write_manifest(tmp_path / "unsafe.json", entries)
    ghost = write_manifest(
        tmp_path / "ghost.json", [manifest_entry("call_a", tenant_id="ghost")], [GHOST_TENANT]
    )

    assert main(["ingest", "--manifest", str(unsafe)]) == EXIT_REJECTED
    assert "error: unsafe_path: recordings.1.file\n" in capsys.readouterr().err
    assert main(["ingest", "--manifest", str(ghost)]) == EXIT_REJECTED
    assert "error: unknown_tenant: ghost\n" in capsys.readouterr().err


def test_file_path_is_stored_exactly_as_in_the_manifest(app_conn: Conn) -> None:
    ingest_manifest(app_conn, load_manifest(MANIFEST_PATH), MANIFEST_PATH.parent)

    with tenant_tx(app_conn, "demo") as conn:
        paths = column(conn, "SELECT file_path FROM recordings ORDER BY external_id")

    assert paths == [f"recordings/call_{n:03d}.wav" for n in range(1, SAMPLE_COUNT + 1)]


def test_file_that_appears_after_ingest_is_not_adopted(app_conn: Conn, tmp_path: Path) -> None:
    manifest = load_manifest(
        write_manifest(tmp_path / "manifest.json", [manifest_entry("call_late")])
    )

    first = ingest_manifest(app_conn, manifest, tmp_path)
    write_audio(tmp_path / "recordings" / "call_late.wav")
    second = ingest_manifest(app_conn, manifest, tmp_path)

    assert (first, second) == (IngestResult(1, 0), IngestResult(0, 1))
    with tenant_tx(app_conn, "demo") as conn:
        row = conn.execute("SELECT audio_sha256, size_bytes FROM recordings").fetchone()
    # The row stays as ingested: a file that appeared later is not silently adopted.
    assert row == (None, None)


def test_concurrent_ingests_insert_every_recording_exactly_once(
    settings: Settings, test_database: str, app_conn: Conn
) -> None:
    manifest = load_manifest(MANIFEST_PATH)

    def run_ingest() -> IngestResult:
        with psycopg.connect(settings.app_dsn(test_database), autocommit=True) as conn:
            return ingest_manifest(conn, manifest, MANIFEST_PATH.parent)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [future.result() for future in [pool.submit(run_ingest), pool.submit(run_ingest)]]

    assert sum(r.inserted for r in results) == SAMPLE_COUNT
    assert sum(r.existing for r in results) == SAMPLE_COUNT
    with tenant_tx(app_conn, "demo") as conn:
        assert count_recordings(conn) == SAMPLE_COUNT


def test_library_create_api_key_stores_only_the_hash(admin_conn: Conn, app_conn: Conn) -> None:
    key = create_api_key(app_conn, "demo")

    row = admin_conn.execute("SELECT tenant_id, key_hash, prefix FROM api_keys").fetchone()
    assert row is not None
    assert (row[0], bytes(row[1]), row[2]) == (
        "demo",
        hashlib.sha256(key.plaintext.encode("utf-8")).digest(),
        key.prefix,
    )


@pytest.mark.parametrize(
    ("tenant", "code"), [("ghost", "unknown_tenant"), ("ACME", "invalid_tenant")]
)
def test_library_create_api_key_rejects_bad_tenants(
    admin_conn: Conn, app_conn: Conn, tenant: str, code: str
) -> None:
    with pytest.raises(ApiKeyError) as excinfo:
        create_api_key(app_conn, tenant)

    assert excinfo.value.code == code
    assert scalar(admin_conn, "SELECT count(*) FROM api_keys") == 0
