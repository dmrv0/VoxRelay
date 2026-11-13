"""Task 1.3 (builder): manifest/ingest edge cases that need no database."""

import errno
import os
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from psycopg import Connection
from psycopg.pq import TransactionStatus
from psycopg.rows import TupleRow

from tests.blocking import call_within
from tests.support import manifest_entry, write_manifest
from voxrelay import ingest as ingest_module
from voxrelay.ingest import (
    FileFacts,
    IngestError,
    IngestResult,
    ManifestRecording,
    file_facts,
    load_manifest,
    resolve_audio_path,
    upsert_recording,
)

SENTINEL = "never-echoed-sentinel"
RECORDED_AT = datetime.fromisoformat("2027-03-05T08:55:00+03:00")
DEADLINE_S = 5


def _recording(tenant_id: str = "demo") -> ManifestRecording:
    return ManifestRecording(
        id="call_a",
        tenant_id=tenant_id,
        file="recordings/call_a.wav",
        language="tr",
        channel="phone",
        recorded_at=RECORDED_AT,
    )


def _load(tmp_path: Path, entry: dict[str, Any]) -> Any:
    return load_manifest(write_manifest(tmp_path / "manifest.json", [entry]))


def _invalid_message(tmp_path: Path, entry: dict[str, Any]) -> str:
    with pytest.raises(IngestError) as excinfo:
        _load(tmp_path, entry)
    assert excinfo.value.code == "invalid_manifest"
    return str(excinfo.value)


def test_epoch_number_is_not_a_timestamp(tmp_path: Path) -> None:
    message = _invalid_message(tmp_path, {**manifest_entry(), "recorded_at": 1700000000})

    assert "recorded_at" in message


@pytest.mark.parametrize("tenant_id", ["ACME", "1acme", "", "acme\n"])
def test_invalid_tenant_id_rejected(tmp_path: Path, tenant_id: str) -> None:
    _invalid_message(tmp_path, manifest_entry(tenant_id=tenant_id))


def test_trailing_newline_in_external_id_rejected(tmp_path: Path) -> None:
    entry = manifest_entry()
    entry["id"] = "call_1\n"

    _invalid_message(tmp_path, entry)


@pytest.mark.parametrize("field", ["file", "language", "channel"])
def test_empty_text_fields_rejected(tmp_path: Path, field: str) -> None:
    _invalid_message(tmp_path, {**manifest_entry(), field: ""})


def test_error_names_the_location_but_never_the_value(tmp_path: Path) -> None:
    message = _invalid_message(tmp_path, manifest_entry(recorded_at=SENTINEL))

    assert "recordings.0.recorded_at" in message
    assert SENTINEL not in message


def test_error_location_keeps_plain_field_names(tmp_path: Path) -> None:
    message = _invalid_message(tmp_path, {**manifest_entry(), "speaker": "agent"})

    assert message == "invalid_manifest: recordings.0.speaker (extra_forbidden)"


@pytest.mark.parametrize(
    "key", ["unsafe key", "a.b", "caf\u00e9", "line\nbreak", "x" * 65, "semi;colon", "tab\t"]
)
def test_error_location_never_echoes_an_unsafe_key(tmp_path: Path, key: str) -> None:
    message = _invalid_message(tmp_path, {**manifest_entry(), key: SENTINEL})

    assert message == "invalid_manifest: recordings.0.<field> (extra_forbidden)"
    assert SENTINEL not in message


def test_error_location_keeps_a_64_character_key(tmp_path: Path) -> None:
    key = "k" * 64

    message = _invalid_message(tmp_path, {**manifest_entry(), key: 1})

    assert message == f"invalid_manifest: recordings.0.{key} (extra_forbidden)"


def test_error_for_malformed_json_has_no_location(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(SENTINEL, encoding="utf-8")

    with pytest.raises(IngestError) as excinfo:
        load_manifest(path)

    assert str(excinfo.value).startswith("invalid_manifest: document")
    assert SENTINEL not in str(excinfo.value)


def test_missing_manifest_file_is_invalid_manifest(tmp_path: Path) -> None:
    with pytest.raises(IngestError) as excinfo:
        load_manifest(tmp_path / "nope.json")

    assert excinfo.value.code == "invalid_manifest"


@pytest.mark.parametrize("file", ["", ".", "recordings/..", "a\0b"])
def test_resolve_audio_path_rejects_base_itself_and_nul_bytes(tmp_path: Path, file: str) -> None:
    with pytest.raises(IngestError) as excinfo:
        resolve_audio_path(tmp_path.resolve(), file)

    assert excinfo.value.code == "unsafe_path"


def test_resolve_audio_path_rejects_symlink_loops(tmp_path: Path) -> None:
    (tmp_path / "a").symlink_to(tmp_path / "b")
    (tmp_path / "b").symlink_to(tmp_path / "a")

    with pytest.raises(IngestError) as excinfo:
        resolve_audio_path(tmp_path.resolve(), "a/x.wav")

    assert excinfo.value.code == "unsafe_path"


def test_resolve_audio_path_accepts_symlink_that_stays_inside(tmp_path: Path) -> None:
    base = tmp_path.resolve()
    (base / "real.wav").write_bytes(b"synthetic")
    (base / "alias.wav").symlink_to(base / "real.wav")

    assert resolve_audio_path(base, "alias.wav") == base / "real.wav"


def test_file_facts_directory_counts_as_missing(tmp_path: Path) -> None:
    assert file_facts(tmp_path) == FileFacts(None, None)


def test_file_facts_empty_file_has_a_hash_and_zero_size(tmp_path: Path) -> None:
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")

    assert file_facts(path) == FileFacts(
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", 0
    )


def test_file_facts_unreadable_file_is_an_error_not_missing(tmp_path: Path) -> None:
    path = tmp_path / "locked.wav"
    path.write_bytes(b"synthetic")
    path.chmod(0)
    try:
        if os.access(path, os.R_OK):  # running as root: permissions do not apply
            pytest.skip("file permissions are not enforced for this user")
        with pytest.raises(PermissionError):
            file_facts(path)
    finally:
        path.chmod(0o600)


def test_file_facts_does_not_follow_a_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"synthetic")
    (tmp_path / "link.wav").symlink_to(outside)
    (tmp_path / "dangling.wav").symlink_to(tmp_path / "nowhere.wav")

    for name in ("link.wav", "dangling.wav"):
        with pytest.raises(IngestError) as excinfo:
            file_facts(tmp_path / name)
        assert excinfo.value.code == "unsafe_path"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX named pipes")
def test_file_facts_fifo_does_not_block_and_counts_as_missing(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe.wav"
    os.mkfifo(fifo)

    assert call_within(DEADLINE_S, lambda: file_facts(fifo)) == FileFacts(None, None)


def test_file_facts_path_below_a_regular_file_is_missing(tmp_path: Path) -> None:
    (tmp_path / "plain.wav").write_bytes(b"synthetic")

    assert file_facts(tmp_path / "plain.wav" / "child.wav") == FileFacts(None, None)


def test_file_facts_reraises_other_os_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def denied(path: object, flags: int) -> int:
        raise OSError(errno.EACCES, "denied")

    monkeypatch.setattr(os, "open", denied)

    with pytest.raises(PermissionError):
        file_facts(Path("anything.wav"))


def test_ingest_result_from_flags() -> None:
    assert IngestResult.from_flags([True, False, True, True]) == IngestResult(3, 1)
    assert IngestResult.from_flags([]) == IngestResult(0, 0)


def _fake_conn(rows: list[tuple[Any, ...] | None]) -> Connection[TupleRow]:
    conn = MagicMock()
    conn.info.transaction_status = TransactionStatus.IDLE
    conn.execute.return_value.fetchone.side_effect = rows
    return cast(Connection[TupleRow], conn)


def test_upsert_recording_refuses_another_tenants_recording() -> None:
    conn = _fake_conn([])

    with pytest.raises(ValueError, match="another tenant"):
        upsert_recording(conn, "acme", _recording("demo"), FileFacts(None, None))

    cast(MagicMock, conn).execute.assert_not_called()


def _no_enqueue(monkeypatch: pytest.MonkeyPatch) -> None:
    """Task 2.1: these tests script only the recordings statements; the enqueue is not under test.

    `raising=False` keeps them valid before and after `voxrelay.ingest` imports `ensure_job`.
    """
    monkeypatch.setattr(ingest_module, "ensure_job", lambda *args, **kwargs: True, raising=False)


def test_upsert_recording_fails_closed_if_a_conflicting_row_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_enqueue(monkeypatch)
    conn = _fake_conn([None, None])  # INSERT conflicted, SELECT finds nothing

    with pytest.raises(RuntimeError, match="vanished"):
        upsert_recording(conn, "demo", _recording(), FileFacts(None, None))


def test_upsert_recording_returns_the_new_id_when_the_insert_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_enqueue(monkeypatch)
    new_id = uuid4()
    conn = _fake_conn([(new_id,)])

    assert upsert_recording(conn, "demo", _recording(), FileFacts("0" * 64, 1)) == (new_id, True)
