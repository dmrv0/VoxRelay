"""Task 3.1: `open_audio_nofollow`, the public no-follow open shared by ingest and transcribe."""

import os
from pathlib import Path

import pytest

from voxrelay.ingest import IngestError, open_audio_nofollow


def test_absent_path_is_none(tmp_path: Path) -> None:
    assert open_audio_nofollow(tmp_path / "absent.wav") is None
    assert open_audio_nofollow(tmp_path / "absent" / "inside.wav") is None


def test_regular_file_gives_a_readable_descriptor(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    path.write_bytes(b"synthetic")

    descriptor = open_audio_nofollow(path)

    assert descriptor is not None
    try:
        assert os.read(descriptor, 100) == b"synthetic"
    finally:
        os.close(descriptor)


def test_symlink_is_refused_not_followed(tmp_path: Path) -> None:
    target = tmp_path / "target.wav"
    target.write_bytes(b"synthetic")
    link = tmp_path / "link.wav"
    link.symlink_to(target)

    with pytest.raises(IngestError) as excinfo:
        open_audio_nofollow(link)

    assert excinfo.value.code == "unsafe_path"
