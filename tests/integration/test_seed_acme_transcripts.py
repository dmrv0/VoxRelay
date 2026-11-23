"""Task 4.2: the acme tenant's synthetic transcripts, sealed and masked by the real masker."""

from pathlib import Path
from typing import Any

import pytest
from psycopg.rows import dict_row

from tests.integration.probes import LogProbe
from tests.integration.queue_fixtures import logged
from tests.integration.sqlutil import Conn, scalar
from tests.integration.transcribe_fixtures import TEST_KEY_B64, fixed_cipher
from tests.support import manifest_entry, write_audio, write_manifest
from voxrelay.cli import main
from voxrelay.crypto import CryptoError, Sealed, transcript_aad
from voxrelay.db.tenancy import tenant_tx
from voxrelay.seed import seed_acme
from voxrelay.stt.clean import source_text
from voxrelay.stt.model import transcript_from_bytes

pytestmark = pytest.mark.db

ACME_TRANSCRIPTS = 3
EXIT_OK = 0
EXIT_FAILED = 1
ALL_TYPES = {"NAME", "PHONE", "EMAIL", "TCKN", "CARD", "IBAN"}


def _rows(admin: Conn) -> list[dict[str, Any]]:
    with admin.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(
            "SELECT * FROM transcripts WHERE tenant_id = 'acme' ORDER BY recording_id"
        ).fetchall()


def _manifest(tmp_path: Path) -> Path:
    write_audio(tmp_path / "recordings" / "call_a.wav")
    return write_manifest(tmp_path / "manifest.json", [manifest_entry("call_a")])


def test_seed_acme_writes_masked_synthetic_transcripts(admin_conn: Conn, app_conn: Conn) -> None:
    seed_acme(app_conn, fixed_cipher())

    rows = _rows(admin_conn)
    assert len(rows) == ACME_TRANSCRIPTS
    seen_types: set[str] = set()
    for row in rows:
        assert row["masked_text"] is not None
        assert row["segments_masked"] is not None
        sealed = Sealed(row["key_id"], bytes(row["raw_nonce"]), bytes(row["raw_ciphertext"]))
        plain = source_text(
            transcript_from_bytes(
                fixed_cipher().open(sealed, transcript_aad("acme", row["recording_id"]))
            ),
            language=row["language"],
        ).text
        entities = admin_conn.execute(
            "SELECT type, raw_start, raw_end FROM pii_entities WHERE recording_id = %s",
            (row["recording_id"],),
        ).fetchall()
        assert entities
        for kind, start, end in entities:
            seen_types.add(str(kind))
            assert plain[start:end] not in row["masked_text"]
        assert "@" not in row["masked_text"]
        assert "@" in plain
    assert ALL_TYPES <= seen_types


def test_seed_acme_transcripts_are_invisible_to_demo_and_sealed_for_acme(
    admin_conn: Conn, app_conn: Conn
) -> None:
    seed_acme(app_conn, fixed_cipher())

    with tenant_tx(app_conn, "demo") as tx:
        assert scalar(tx, "SELECT count(*) FROM transcripts") == 0
        assert scalar(tx, "SELECT count(*) FROM pii_entities") == 0
    with tenant_tx(app_conn, "acme") as tx:
        assert scalar(tx, "SELECT count(*) FROM transcripts") == ACME_TRANSCRIPTS
    for row in _rows(admin_conn):
        sealed = Sealed(row["key_id"], bytes(row["raw_nonce"]), bytes(row["raw_ciphertext"]))
        fixed_cipher().open(sealed, transcript_aad("acme", row["recording_id"]))
        with pytest.raises(CryptoError):
            fixed_cipher().open(sealed, transcript_aad("demo", row["recording_id"]))


def test_seeding_twice_changes_nothing(admin_conn: Conn, app_conn: Conn) -> None:
    seed_acme(app_conn, fixed_cipher())
    before = _rows(admin_conn)
    entities_before = scalar(admin_conn, "SELECT count(*) FROM pii_entities")

    seed_acme(app_conn, fixed_cipher())

    after = _rows(admin_conn)
    assert len(after) == ACME_TRANSCRIPTS
    for old, new in zip(before, after, strict=True):
        for name in ("raw_ciphertext", "raw_nonce", "masked_text", "masked_at", "created_at"):
            assert new[name] == old[name]
    assert scalar(admin_conn, "SELECT count(*) FROM pii_entities") == entities_before


def test_acme_jobs_stay_done_after_seeding_transcripts(admin_conn: Conn, app_conn: Conn) -> None:
    seed_acme(app_conn, fixed_cipher())

    rows = admin_conn.execute("SELECT step, state FROM jobs WHERE tenant_id = 'acme'").fetchall()

    assert rows == [("done", "done")] * ACME_TRANSCRIPTS


def test_ingest_seed_acme_requires_transcript_key(
    admin_conn: Conn,
    cli_env: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    log_probe: LogProbe,
) -> None:
    monkeypatch.delenv("TRANSCRIPT_KEY", raising=False)
    manifest = _manifest(tmp_path)

    code = main(["ingest", "--manifest", str(manifest), "--seed-acme"])

    assert code == EXIT_FAILED
    assert logged(log_probe, "cli.failed")
    assert scalar(admin_conn, "SELECT count(*) FROM recordings") == 0
    assert scalar(admin_conn, "SELECT count(*) FROM transcripts") == 0


def test_ingest_without_seed_needs_no_transcript_key(
    admin_conn: Conn, cli_env: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRANSCRIPT_KEY", raising=False)
    manifest = _manifest(tmp_path)

    assert main(["ingest", "--manifest", str(manifest)]) == EXIT_OK

    assert scalar(admin_conn, "SELECT count(*) FROM recordings") == 1


def test_ingest_seed_acme_with_a_key_seeds_transcripts(
    admin_conn: Conn, cli_env: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TRANSCRIPT_KEY", TEST_KEY_B64)
    manifest = _manifest(tmp_path)

    assert main(["ingest", "--manifest", str(manifest), "--seed-acme"]) == EXIT_OK

    assert len(_rows(admin_conn)) == ACME_TRANSCRIPTS
