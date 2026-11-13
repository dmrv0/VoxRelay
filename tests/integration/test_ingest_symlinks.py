"""Reviewer fix 2 (3.1): ingest refuses an audio path through a symlink, inside the base too."""

from pathlib import Path

import pytest

from tests.integration.sqlutil import Conn, count_recordings
from tests.support import manifest_entry, write_audio, write_manifest
from voxrelay.ingest import IngestError, ingest_manifest, load_manifest

pytestmark = pytest.mark.db


def test_a_symlink_to_a_file_inside_the_base_rejects_the_whole_manifest(
    admin_conn: Conn, app_conn: Conn, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    write_audio(base / "recordings" / "call_a.wav")
    (base / "recordings" / "call_b.wav").symlink_to("call_a.wav")
    manifest = load_manifest(
        write_manifest(base / "manifest.json", [manifest_entry("call_a"), manifest_entry("call_b")])
    )

    with pytest.raises(IngestError) as excinfo:
        ingest_manifest(app_conn, manifest, base)

    assert str(excinfo.value) == "unsafe_path: recordings.1.file"
    assert count_recordings(admin_conn) == 0


def test_a_symlinked_directory_inside_the_base_rejects_the_manifest(
    admin_conn: Conn, app_conn: Conn, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    write_audio(base / "real" / "call_a.wav")
    (base / "recordings").symlink_to("real", target_is_directory=True)
    manifest = load_manifest(write_manifest(base / "manifest.json", [manifest_entry("call_a")]))

    with pytest.raises(IngestError) as excinfo:
        ingest_manifest(app_conn, manifest, base)

    assert str(excinfo.value) == "unsafe_path: recordings.0.file"
    assert count_recordings(admin_conn) == 0
