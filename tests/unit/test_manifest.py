"""Task 1.3: manifest parsing, path safety and file facts (pure; no database)."""

import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tests.support import MANIFEST_PATH, SAMPLE_COUNT, manifest_entry, write_manifest
from voxrelay.ingest import (
    FileFacts,
    IngestError,
    Manifest,
    file_facts,
    load_manifest,
    resolve_audio_path,
)
from voxrelay.seed import ACME_RECORDINGS, ACME_TENANT_ID

MULTI_CHUNK_BYTES = 2 * 1024 * 1024 + 123
ACME_COUNT = 3


def _expect_invalid(path: Path) -> None:
    with pytest.raises(IngestError) as excinfo:
        load_manifest(path)
    assert excinfo.value.code == "invalid_manifest"


def test_load_sample_manifest() -> None:
    manifest = load_manifest(MANIFEST_PATH)

    assert isinstance(manifest, Manifest)
    assert len(manifest.recordings) == SAMPLE_COUNT
    assert [tenant.id for tenant in manifest.tenants] == ["demo"]
    assert {rec.tenant_id for rec in manifest.recordings} == {"demo"}
    assert all(rec.recorded_at.utcoffset() == timedelta(hours=3) for rec in manifest.recordings)
    assert manifest.recordings[0].id == "call_001"
    assert manifest.recordings[0].file == "recordings/call_001.wav"


def test_naive_recorded_at_rejected(tmp_path: Path) -> None:
    entry = manifest_entry(recorded_at="2027-03-05T08:55:00")

    _expect_invalid(write_manifest(tmp_path / "manifest.json", [entry]))


def test_unknown_field_rejected(tmp_path: Path) -> None:
    entry = {**manifest_entry(), "speaker": "agent"}

    _expect_invalid(write_manifest(tmp_path / "manifest.json", [entry]))


def test_duplicate_external_id_rejected(tmp_path: Path) -> None:
    entries = [manifest_entry("call_001"), manifest_entry("call_001", file="recordings/b.wav")]

    _expect_invalid(write_manifest(tmp_path / "manifest.json", entries))


def test_same_external_id_in_two_tenants_is_allowed(tmp_path: Path) -> None:
    tenants = [{"id": "demo", "name": "VoxRelay"}, {"id": "acme", "name": "Acme"}]
    entries = [manifest_entry("call_001"), manifest_entry("call_001", tenant_id="acme")]

    manifest = load_manifest(write_manifest(tmp_path / "manifest.json", entries, tenants))

    assert [(rec.tenant_id, rec.id) for rec in manifest.recordings] == [
        ("demo", "call_001"),
        ("acme", "call_001"),
    ]


def test_malformed_json_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text('{"tenants": [', encoding="utf-8")

    _expect_invalid(path)


@pytest.mark.parametrize("bad_id", ["", "../x", "rec 1", "rec/1", "a" * 65])
def test_invalid_external_id_rejected(tmp_path: Path, bad_id: str) -> None:
    entry = manifest_entry("call_001")
    entry["id"] = bad_id

    _expect_invalid(write_manifest(tmp_path / "manifest.json", [entry]))


def test_resolve_audio_path_accepts_missing_file_inside_base(tmp_path: Path) -> None:
    base = tmp_path.resolve()

    resolved = resolve_audio_path(base, "recordings/not_there_yet.wav")

    assert resolved.is_absolute()
    assert resolved.resolve() == (base / "recordings" / "not_there_yet.wav").resolve()


@pytest.mark.parametrize(
    "file",
    ["../outside.wav", "recordings/../../outside.wav", "/etc/passwd", "recordings/link.wav"],
)
def test_resolve_audio_path_rejects_escape(tmp_path: Path, file: str) -> None:
    base = tmp_path / "base"
    (base / "recordings").mkdir(parents=True)
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"synthetic")
    (base / "recordings" / "link.wav").symlink_to(outside)

    with pytest.raises(IngestError) as excinfo:
        resolve_audio_path(base.resolve(), file)

    assert excinfo.value.code == "unsafe_path"


def test_file_facts_hashes_and_sizes(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    path.write_bytes(b"synthetic-bytes")

    facts = file_facts(path)

    assert facts == FileFacts(
        hashlib.sha256(b"synthetic-bytes").hexdigest(), len(b"synthetic-bytes")
    )


def test_file_facts_reads_files_larger_than_one_chunk(tmp_path: Path) -> None:
    data = bytes(i % 251 for i in range(MULTI_CHUNK_BYTES))
    path = tmp_path / "big.wav"
    path.write_bytes(data)

    facts = file_facts(path)

    assert facts.sha256_hex == hashlib.sha256(data).hexdigest()
    assert facts.size_bytes == MULTI_CHUNK_BYTES


def test_file_facts_missing_file_is_none_none(tmp_path: Path) -> None:
    assert file_facts(tmp_path / "missing.wav") == FileFacts(None, None)


def test_acme_seed_definitions() -> None:
    assert ACME_TENANT_ID == "acme"
    assert len(ACME_RECORDINGS) == ACME_COUNT
    assert [rec.id for rec in ACME_RECORDINGS] == ["call_001", "acme_002", "acme_003"]
    assert [rec.file for rec in ACME_RECORDINGS] == [
        "seed/acme_001.wav",
        "seed/acme_002.wav",
        "seed/acme_003.wav",
    ]
    assert [rec.recorded_at for rec in ACME_RECORDINGS] == [
        datetime.fromisoformat("2027-03-08T10:00:00+03:00"),
        datetime.fromisoformat("2027-03-08T11:30:00+03:00"),
        datetime.fromisoformat("2027-03-09T09:15:00+03:00"),
    ]
    assert {rec.tenant_id for rec in ACME_RECORDINGS} == {"acme"}
    assert {rec.language for rec in ACME_RECORDINGS} == {"tr"}
    assert {rec.channel for rec in ACME_RECORDINGS} == {"phone"}
