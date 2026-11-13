"""Task 1.3: manifest ingest through the real path (library + CLI) against Postgres."""

import hashlib
import logging
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest

from tests.integration.probes import LogProbe
from tests.integration.sqlutil import Conn, column, count_recordings, scalar
from tests.integration.transcribe_fixtures import TEST_KEY_B64, fixed_cipher
from tests.support import (
    MANIFEST_PATH,
    SAMPLE_COUNT,
    SAMPLE_DUPLICATE_IDS,
    SAMPLE_DUPLICATE_RECORDED_AT,
    SAMPLE_FIRST_RECORDED_AT,
    SAMPLE_TRUNCATED_BYTES,
    SAMPLE_TRUNCATED_ID,
    VOXRELAY_TENANT,
    manifest_entry,
    write_audio,
    write_manifest,
)
from voxrelay.cli import main
from voxrelay.config import Settings
from voxrelay.db.tenancy import tenant_tx
from voxrelay.ingest import IngestResult, ingest_manifest, load_manifest
from voxrelay.seed import seed_acme

pytestmark = pytest.mark.db


@pytest.fixture(autouse=True)
def _transcript_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ingest --seed-acme` seals the synthetic transcripts: it needs TRANSCRIPT_KEY (Task 4.2)."""
    monkeypatch.setenv("TRANSCRIPT_KEY", TEST_KEY_B64)


ACME_RECORDINGS = 3
EXIT_OK = 0
EXIT_USAGE = 2
GHOST_TENANT = {"id": "ghost", "name": "Ghost Tenant"}
ACME_IDS = {"call_001", "acme_002", "acme_003"}

PROBE_SETUP = (
    "CREATE SCHEMA probe",
    "CREATE TABLE probe.sessions (login_role text)",
    "CREATE FUNCTION probe.note() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER"
    " SET search_path = pg_catalog AS $$"
    " BEGIN INSERT INTO probe.sessions VALUES (session_user); RETURN NEW; END $$",
    "CREATE TRIGGER probe_note BEFORE INSERT ON public.recordings"
    " FOR EACH ROW EXECUTE FUNCTION probe.note()",
)


def _real_args(*extra: str) -> list[str]:
    return ["ingest", "--manifest", str(MANIFEST_PATH), *extra]


def _tmp_args(manifest: Path, *extra: str) -> list[str]:
    return ["ingest", "--manifest", str(manifest), *extra]


def _count_for(conn: Conn, tenant_id: str) -> int:
    with tenant_tx(conn, tenant_id) as scoped:
        return count_recordings(scoped)


def _external_ids(conn: Conn, tenant_id: str) -> list[str]:
    with tenant_tx(conn, tenant_id) as scoped:
        return [str(v) for v in column(scoped, "SELECT external_id FROM recordings ORDER BY 1")]


def _tmp_manifest(tmp_path: Path, ids: tuple[str, ...], *, with_audio: bool = True) -> Path:
    for index, rec_id in enumerate(ids):
        if with_audio:
            write_audio(tmp_path / "recordings" / f"{rec_id}.wav", seed=index)
    entries = [manifest_entry(rec_id) for rec_id in ids]
    return write_manifest(tmp_path / "manifest.json", entries)


def test_ingest_twice_yields_one_row_per_entry(app_conn: Conn) -> None:
    manifest = load_manifest(MANIFEST_PATH)

    first = ingest_manifest(app_conn, manifest, MANIFEST_PATH.parent)
    second = ingest_manifest(app_conn, manifest, MANIFEST_PATH.parent)

    assert first == IngestResult(inserted=SAMPLE_COUNT, existing=0)
    assert second == IngestResult(inserted=0, existing=SAMPLE_COUNT)
    assert _count_for(app_conn, "demo") == SAMPLE_COUNT


def test_byte_identical_duplicate_is_a_separate_recording(app_conn: Conn) -> None:
    ingest_manifest(app_conn, load_manifest(MANIFEST_PATH), MANIFEST_PATH.parent)

    with tenant_tx(app_conn, "demo") as conn:
        rows = conn.execute(
            "SELECT external_id, id, audio_sha256, recorded_at FROM recordings"
            " WHERE external_id = ANY(%s) ORDER BY external_id",
            (list(SAMPLE_DUPLICATE_IDS),),
        ).fetchall()

    (id_1, uuid_1, sha_1, at_1), (id_2, uuid_2, sha_2, at_2) = rows
    assert (id_1, id_2) == SAMPLE_DUPLICATE_IDS
    assert uuid_1 != uuid_2
    assert sha_1 == sha_2
    assert at_1 == datetime.fromisoformat(SAMPLE_FIRST_RECORDED_AT)
    assert at_2 == datetime.fromisoformat(SAMPLE_DUPLICATE_RECORDED_AT)


def test_sha256_and_size_stored(app_conn: Conn) -> None:
    ingest_manifest(app_conn, load_manifest(MANIFEST_PATH), MANIFEST_PATH.parent)

    with tenant_tx(app_conn, "demo") as conn:
        rows = conn.execute(
            "SELECT external_id, file_path, audio_sha256, size_bytes FROM recordings"
        ).fetchall()

    assert len(rows) == SAMPLE_COUNT
    sizes = {external_id: size for external_id, _, _, size in rows}
    assert sizes[SAMPLE_TRUNCATED_ID] == SAMPLE_TRUNCATED_BYTES
    for _, file_path, sha256_hex, size_bytes in rows:
        audio = MANIFEST_PATH.parent / file_path
        with audio.open("rb") as handle:
            assert sha256_hex == hashlib.file_digest(handle, "sha256").hexdigest()
        assert size_bytes == audio.stat().st_size


def test_acme_seed_present(app_conn: Conn, cli_env: str) -> None:
    assert main(_real_args("--seed-acme")) == EXIT_OK

    assert set(_external_ids(app_conn, "acme")) == ACME_IDS

    assert main(_real_args("--seed-acme")) == EXIT_OK
    assert _count_for(app_conn, "acme") == ACME_RECORDINGS


def test_seed_acme_is_idempotent(app_conn: Conn) -> None:
    first = seed_acme(app_conn, fixed_cipher())
    second = seed_acme(app_conn, fixed_cipher())

    assert first == IngestResult(inserted=ACME_RECORDINGS, existing=0)
    assert second == IngestResult(inserted=0, existing=ACME_RECORDINGS)


def test_ingest_without_flag_does_not_seed_acme(
    app_conn: Conn, admin_conn: Conn, cli_env: str
) -> None:
    assert main(_real_args()) == EXIT_OK

    assert _count_for(app_conn, "demo") == SAMPLE_COUNT
    assert scalar(admin_conn, "SELECT count(*) FROM recordings WHERE tenant_id = 'acme'") == 0


def test_acme_rows_invisible_to_demo(app_conn: Conn, api_conn: Conn, cli_env: str) -> None:
    assert main(_real_args("--seed-acme")) == EXIT_OK

    for conn in (app_conn, api_conn):
        with tenant_tx(conn, "demo") as scoped:
            assert count_recordings(scoped) == SAMPLE_COUNT
            acme_like = scalar(
                scoped, "SELECT count(*) FROM recordings WHERE external_id LIKE 'acme_%'"
            )
            assert acme_like == 0
            call_001 = scoped.execute(
                "SELECT audio_sha256 FROM recordings WHERE external_id = 'call_001'"
            ).fetchall()
            assert len(call_001) == 1
            assert call_001[0][0] is not None
        with tenant_tx(conn, "acme") as scoped:
            assert count_recordings(scoped) == ACME_RECORDINGS
            acme_hash = scalar(
                scoped, "SELECT audio_sha256 FROM recordings WHERE external_id = 'call_001'"
            )
            assert acme_hash is None


def test_ingest_unknown_tenant_inserts_nothing(
    admin_conn: Conn, cli_env: str, tmp_path: Path
) -> None:
    write_audio(tmp_path / "recordings" / "call_a.wav")
    entries = [manifest_entry("call_a"), manifest_entry("ghost_1", tenant_id="ghost")]
    manifest = write_manifest(tmp_path / "manifest.json", entries, [VOXRELAY_TENANT, GHOST_TENANT])

    assert main(_tmp_args(manifest)) == EXIT_USAGE

    assert count_recordings(admin_conn) == 0


@pytest.mark.parametrize("unsafe", ["../etc/passwd", "/etc/passwd"])
def test_ingest_rejects_unsafe_path(
    admin_conn: Conn, cli_env: str, tmp_path: Path, unsafe: str
) -> None:
    write_audio(tmp_path / "recordings" / "call_a.wav")
    entries = [manifest_entry("call_a"), manifest_entry("call_b", file=unsafe)]
    manifest = write_manifest(tmp_path / "manifest.json", entries)

    assert main(_tmp_args(manifest)) == EXIT_USAGE

    assert count_recordings(admin_conn) == 0


def test_ingest_rejects_invalid_manifest(admin_conn: Conn, cli_env: str, tmp_path: Path) -> None:
    write_audio(tmp_path / "recordings" / "call_a.wav")
    entries = [
        manifest_entry("call_a"),
        manifest_entry("call_b", recorded_at="2027-03-05T08:55:00"),
    ]
    manifest = write_manifest(tmp_path / "manifest.json", entries)

    assert main(_tmp_args(manifest)) == EXIT_USAGE

    assert count_recordings(admin_conn) == 0


def test_ingest_missing_file_row_kept_with_null_hash(
    admin_conn: Conn, cli_env: str, tmp_path: Path, log_probe: LogProbe
) -> None:
    manifest = _tmp_manifest(tmp_path, ("call_missing",), with_audio=False)

    assert main(_tmp_args(manifest)) == EXIT_OK

    row = admin_conn.execute(
        "SELECT audio_sha256 IS NULL, size_bytes IS NULL FROM recordings"
        " WHERE tenant_id = 'demo' AND external_id = 'call_missing'"
    ).fetchone()
    assert row == (True, True)
    warnings = log_probe.by_event("ingest.audio_missing")
    assert len(warnings) == 1
    assert warnings[0].levelno == logging.WARNING
    assert getattr(warnings[0], "tenant_id", None) == "demo"
    assert getattr(warnings[0], "external_id", None) == "call_missing"
    assert getattr(warnings[0], "error_code", None) == "audio_missing"


def test_reingest_after_file_change_keeps_original_hash(app_conn: Conn, tmp_path: Path) -> None:
    audio = tmp_path / "recordings" / "call_a.wav"
    original = write_audio(audio, size=4096, seed=1)
    manifest = load_manifest(_tmp_manifest(tmp_path, ("call_a",), with_audio=False))

    first = ingest_manifest(app_conn, manifest, tmp_path)
    write_audio(audio, size=8192, seed=9)
    second = ingest_manifest(app_conn, manifest, tmp_path)

    assert first == IngestResult(inserted=1, existing=0)
    assert second == IngestResult(inserted=0, existing=1)
    with tenant_tx(app_conn, "demo") as conn:
        row = conn.execute("SELECT audio_sha256, size_bytes FROM recordings").fetchone()
    assert row == (hashlib.sha256(original).hexdigest(), len(original))


@pytest.fixture
def probe_schema(admin_conn: Conn) -> Iterator[None]:
    """A trigger on recordings that records the login role of every inserting session."""
    for statement in PROBE_SETUP:
        admin_conn.execute(statement)
    try:
        yield
    finally:
        admin_conn.execute("DROP SCHEMA probe CASCADE")


def _forbidden_admin_dsn(self: Settings, database: str | None = None) -> str:
    raise AssertionError("the ingest CLI must never build the admin DSN")


def test_ingest_cli_uses_app_role(
    admin_conn: Conn,
    cli_env: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    probe_schema: None,
) -> None:
    manifest = _tmp_manifest(tmp_path, ("call_a", "call_b"))
    # The compose `ingest` service only receives APP_DB_PASSWORD (plus host/port/db).
    for name in ("POSTGRES_PASSWORD", "API_DB_PASSWORD", "POSTGRES_USER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(Settings, "admin_dsn", _forbidden_admin_dsn)

    assert main(_tmp_args(manifest)) == EXIT_OK

    roles = column(admin_conn, "SELECT login_role FROM probe.sessions")
    assert roles, "the trigger saw no insert: did the CLI write through another path?"
    assert set(roles) == {"voxrelay_app"}


def test_ingest_logs_inserted_and_existing_counts(
    cli_env: str, tmp_path: Path, log_probe: LogProbe
) -> None:
    manifest = _tmp_manifest(tmp_path, ("call_a", "call_b"))

    assert main(_tmp_args(manifest)) == EXIT_OK
    inserted_events = log_probe.by_event("ingest.recording_inserted")
    first_done = log_probe.by_event("ingest.completed")[-1]

    assert {getattr(r, "external_id", None) for r in inserted_events} == {"call_a", "call_b"}
    assert {getattr(r, "tenant_id", None) for r in inserted_events} == {"demo"}
    assert (getattr(first_done, "inserted", None), getattr(first_done, "existing", None)) == (2, 0)

    assert main(_tmp_args(manifest)) == EXIT_OK
    second_done = log_probe.by_event("ingest.completed")[-1]

    assert len(log_probe.by_event("ingest.recording_inserted")) == len(inserted_events)
    assert (getattr(second_done, "inserted", None), getattr(second_done, "existing", None)) == (
        0,
        2,
    )
