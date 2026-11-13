"""Reviewer fix 2 (3.1): `locate_audio` refuses a symlink anywhere on an audio path."""

from pathlib import Path

import pytest

from voxrelay.ingest import IngestError, locate_audio, resolve_audio_path


def _base(tmp_path: Path) -> Path:
    base = tmp_path.resolve() / "base"
    (base / "recordings").mkdir(parents=True)
    (base / "recordings" / "a.wav").write_bytes(b"synthetic")
    return base


@pytest.mark.parametrize(
    "file",
    [
        "recordings/a.wav",
        "recordings/./a.wav",
        "recordings//a.wav",
        "recordings/../recordings/a.wav",
        "./recordings/a.wav",
        "recordings/not_there_yet.wav",
    ],
)
def test_plain_paths_are_accepted_in_any_spelling(tmp_path: Path, file: str) -> None:
    base = _base(tmp_path)

    assert locate_audio(base, file) == resolve_audio_path(base, file)
    assert locate_audio(base, file).parent == base / "recordings"


def test_a_symlink_to_a_file_inside_the_base_is_refused(tmp_path: Path) -> None:
    base = _base(tmp_path)
    (base / "recordings" / "link.wav").symlink_to("a.wav")

    with pytest.raises(IngestError) as excinfo:
        locate_audio(base, "recordings/link.wav")

    assert excinfo.value.code == "unsafe_path"
    assert resolve_audio_path(base, "recordings/link.wav") == base / "recordings" / "a.wav"


def test_a_symlinked_directory_inside_the_base_is_refused(tmp_path: Path) -> None:
    base = _base(tmp_path)
    (base / "alias").symlink_to("recordings", target_is_directory=True)

    with pytest.raises(IngestError) as excinfo:
        locate_audio(base, "alias/a.wav")

    assert excinfo.value.code == "unsafe_path"


def test_a_dangling_symlink_is_refused(tmp_path: Path) -> None:
    base = _base(tmp_path)
    (base / "recordings" / "dangling.wav").symlink_to("nowhere.wav")

    with pytest.raises(IngestError) as excinfo:
        locate_audio(base, "recordings/dangling.wav")

    assert excinfo.value.code == "unsafe_path"


@pytest.mark.parametrize("file", ["../outside.wav", "/etc/passwd", "", ".", "a\0b"])
def test_everything_resolve_audio_path_refuses_is_still_refused(tmp_path: Path, file: str) -> None:
    with pytest.raises(IngestError) as excinfo:
        locate_audio(_base(tmp_path), file)

    assert excinfo.value.code == "unsafe_path"
