"""Reviewer fix 3 (3.1): the manifest's `language` must be one the `transcripts` table accepts."""

from pathlib import Path

import pytest

from tests.support import manifest_entry, write_manifest
from voxrelay.ingest import IngestError, load_manifest

SENTINEL = "SENTETIKLANGQX"


def _load(tmp_path: Path, language: str) -> str:
    entry = {**manifest_entry(), "language": language}
    return load_manifest(write_manifest(tmp_path / "manifest.json", [entry])).recordings[0].language


@pytest.mark.parametrize("language", ["tr", "TR", "tr-TR", "a", "a" * 16])
def test_valid_language_codes_are_accepted(tmp_path: Path, language: str) -> None:
    assert _load(tmp_path, language) == language


@pytest.mark.parametrize(
    "language", ["tr_TR", "tr TR", "tr\n", "tr1", "a" * 17, "türkçe", SENTINEL + "1"]
)
def test_other_language_values_are_an_invalid_manifest(tmp_path: Path, language: str) -> None:
    with pytest.raises(IngestError) as excinfo:
        _load(tmp_path, language)

    assert excinfo.value.code == "invalid_manifest"
    assert str(excinfo.value) == "invalid_manifest: recordings.0.language (string_pattern_mismatch)"
    assert SENTINEL not in str(excinfo.value)
