"""Task 1.2: migration file discovery (pure; no database)."""

import hashlib
from pathlib import Path

import pytest

from voxrelay.db.migrate import MIGRATIONS_DIR, Migration, MigrationError, discover

REAL_FILES = [
    "0001_tenants.sql",
    "0002_api_keys.sql",
    "0003_recordings.sql",
    "0004_jobs.sql",
    "0005_transcripts.sql",
    "0006_pii.sql",
    "0007_masker_version.sql",
    "0008_masker_version_needs_mask.sql",
    "0009_extractions.sql",
    "0010_meetings.sql",
    "0011_meetings_unresolved_check.sql",
    "0012_rate_limits.sql",
    "0013_crm_actions.sql",
    "0014_api_grants.sql",
]
# Task 5.1: migration 0009 adds `extractions` and `complaints`; Task 5.2: 0010 adds `meetings`;
# 0011 tightens its `meetings_unresolved` check (a NULL reason no longer passes); Task 6.1: 0012
# adds the shared `rate_limits` table; Task 6.2: 0013 adds the `crm_actions` outbox; Task 7.1: 0014
# grants the read API its column-level SELECTs; the English language pack: 0015 adds the SSN, NINO
# and POSTCODE entity types.
LATEST_VERSION = 15


def _touch(directory: Path, *names: str) -> None:
    for name in names:
        (directory / name).write_text(f"-- {name}\n", encoding="utf-8")


@pytest.mark.parametrize("bad_name", ["1_init.sql", "0001-Init.sql", "0001_Init.sql", "init.sql"])
def test_bad_migration_names_rejected(tmp_path: Path, bad_name: str) -> None:
    _touch(tmp_path, "0001_ok.sql", bad_name)

    with pytest.raises(MigrationError):
        discover(tmp_path)


def test_duplicate_versions_rejected(tmp_path: Path) -> None:
    _touch(tmp_path, "0001_a.sql", "0001_b.sql")

    with pytest.raises(MigrationError):
        discover(tmp_path)


def test_discover_sorts_by_version_and_checksums_file_bytes(tmp_path: Path) -> None:
    (tmp_path / "0002_second.sql").write_bytes(b"SELECT 2;\n")
    (tmp_path / "0001_first.sql").write_bytes(b"SELECT 1;\n")

    found = discover(tmp_path)

    assert [m.version for m in found] == [1, 2]
    assert [m.path for m in found] == [tmp_path / "0001_first.sql", tmp_path / "0002_second.sql"]
    assert found[0].checksum == hashlib.sha256(b"SELECT 1;\n").hexdigest()
    assert found[1].checksum == hashlib.sha256(b"SELECT 2;\n").hexdigest()
    assert all(isinstance(m, Migration) for m in found)
    assert "first" in found[0].name


def test_real_migrations_directory_has_the_expected_files() -> None:
    found = discover(MIGRATIONS_DIR)

    assert [m.version for m in found] == [*range(1, LATEST_VERSION), LATEST_VERSION]
    assert [m.path.name for m in found[:-1]] == REAL_FILES
    assert found[-1].path.name == "0015_pii_types_en.sql"
    assert found[-1].path.name.endswith(".sql")
