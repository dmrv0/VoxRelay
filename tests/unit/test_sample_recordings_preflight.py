"""The tracked sample recordings' WAV headers pass (or visibly fail) the preflight; no STT here.

`samples/` is synthetic and regenerable (`scripts/make_samples.py`). The opt-in test at the end
runs the same header checks over any private recordings set kept in `local/<name>/manifest.json`
(`local/` is git ignored; skipped when there is none), so a real set can be checked without ever
being tracked.
"""

import json
from pathlib import Path

import pytest

from scripts.make_samples import SAMPLES, audio_for, manifest
from tests.support import (
    MANIFEST_PATH,
    REPO_ROOT,
    SAMPLE_COUNT,
    SAMPLE_DUPLICATE_IDS,
    SAMPLE_TRUNCATED_BYTES,
    SAMPLE_TRUNCATED_ID,
)
from voxrelay.stt.audio import MAX_AUDIO_BYTES, AudioError, AudioIssue, inspect_wav

MAX_SECONDS = 4.0
MAX_TOTAL_BYTES = 1_000_000
LOCAL_MANIFESTS = sorted((REPO_ROOT / "local").glob("*/manifest.json"))


def _paths(manifest_path: Path) -> dict[str, Path]:
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))["recordings"]
    return {entry["id"]: manifest_path.parent / entry["file"] for entry in entries}


def test_the_truncated_sample_fails_the_preflight_as_truncated() -> None:
    data = _paths(MANIFEST_PATH)[SAMPLE_TRUNCATED_ID].read_bytes()

    assert len(data) == SAMPLE_TRUNCATED_BYTES
    with pytest.raises(AudioError) as excinfo:
        inspect_wav(data)
    assert excinfo.value.issue is AudioIssue.TRUNCATED


def test_the_other_samples_pass_the_preflight() -> None:
    durations: dict[str, float] = {}
    for external_id, path in _paths(MANIFEST_PATH).items():
        if external_id == SAMPLE_TRUNCATED_ID:
            continue
        data = path.read_bytes()
        info = inspect_wav(data)
        assert (info.channels, info.sample_rate, info.bits_per_sample) == (2, 8000, 16)
        assert 0 < info.duration_s <= MAX_SECONDS, external_id
        assert len(data) <= MAX_AUDIO_BYTES, external_id
        durations[external_id] = info.duration_s

    assert len(durations) == SAMPLE_COUNT - 1
    first, second = SAMPLE_DUPLICATE_IDS
    assert durations[first] == durations[second]


def test_the_duplicate_sample_is_byte_identical_to_its_original() -> None:
    paths = _paths(MANIFEST_PATH)
    first, second = SAMPLE_DUPLICATE_IDS

    assert paths[first].read_bytes() == paths[second].read_bytes()


def test_tracked_samples_equal_what_the_script_generates() -> None:
    paths = _paths(MANIFEST_PATH)

    assert json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) == manifest()
    for sample in SAMPLES:
        assert paths[sample.ident].read_bytes() == audio_for(sample), sample.ident
    assert sum(p.stat().st_size for p in paths.values()) < MAX_TOTAL_BYTES


@pytest.mark.skipif(not LOCAL_MANIFESTS, reason="no private set under local/")
@pytest.mark.parametrize("manifest_path", LOCAL_MANIFESTS, ids=lambda p: p.parent.name)
def test_a_private_local_set_passes_or_fails_visibly(manifest_path: Path) -> None:
    """Every recording is a valid PCM WAV, or is rejected as truncated (never anything else)."""
    paths = _paths(manifest_path)
    assert paths

    for external_id, path in paths.items():
        data = path.read_bytes()
        try:
            info = inspect_wav(data)
        except AudioError as error:
            assert error.issue is AudioIssue.TRUNCATED, external_id
        else:
            assert info.sample_rate > 0, external_id
            assert len(data) <= MAX_AUDIO_BYTES, external_id
