"""Task 3.1 (builder): bounded reads, the language pattern and the worker's audio flag."""

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from voxrelay.cli import _build_parser
from voxrelay.steps.transcribe import DEFAULT_AUDIO_BASE_DIR, _read_bounded, read_audio
from voxrelay.stt.audio import AudioError, AudioIssue
from voxrelay.stt.model import LANGUAGE_RE, Transcript

PAYLOAD = b"x" * 20
LIMIT = 10
VALID_LANGUAGES = ["tr", "TR", "tr-TR", "a", "a" * 16]
INVALID_LANGUAGES = ["", "tr_TR", "tr TR", "tr\n", "tr1", "a" * 17, "türkçe"]


def _pipe_with(data: bytes) -> int:
    """The read end of a pipe holding `data`, already closed for writing (so it ends in EOF)."""
    read_end, write_end = os.pipe()
    os.write(write_end, data)
    os.close(write_end)
    return read_end


def test_a_file_that_grows_past_the_limit_while_it_is_read_is_too_large() -> None:
    descriptor = _pipe_with(PAYLOAD)
    try:
        with pytest.raises(AudioError) as excinfo:
            _read_bounded(descriptor, LIMIT)
    finally:
        os.close(descriptor)

    assert excinfo.value.issue is AudioIssue.TOO_LARGE


def test_a_read_up_to_the_limit_returns_everything() -> None:
    descriptor = _pipe_with(PAYLOAD)
    try:
        assert _read_bounded(descriptor, len(PAYLOAD)) == PAYLOAD
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("language", VALID_LANGUAGES)
def test_language_pattern_accepts_codes_the_table_accepts(language: str) -> None:
    assert LANGUAGE_RE.match(language)
    assert Transcript(text="", language=language, duration_s=1.0).language == language


@pytest.mark.parametrize("language", INVALID_LANGUAGES)
def test_language_pattern_rejects_what_the_table_would(language: str) -> None:
    assert LANGUAGE_RE.match(language) is None
    with pytest.raises(ValidationError):
        Transcript(text="", language=language, duration_s=1.0)


def test_worker_audio_base_dir_defaults_to_the_image_directory(tmp_path: Path) -> None:
    parser = _build_parser()

    assert parser.parse_args(["worker"]).audio_base_dir == DEFAULT_AUDIO_BASE_DIR == Path("/app")
    assert (
        parser.parse_args(["worker", "--audio-base-dir", str(tmp_path)]).audio_base_dir == tmp_path
    )


def _identical_pair(tmp_path: Path) -> Path:
    base = tmp_path / "base"
    (base / "recordings").mkdir(parents=True)
    (base / "recordings" / "a.wav").write_bytes(b"synthetic")
    return base


def test_a_symlink_to_a_byte_identical_file_inside_the_base_is_unsafe(tmp_path: Path) -> None:
    base = _identical_pair(tmp_path)
    (base / "recordings" / "link.wav").symlink_to("a.wav")

    with pytest.raises(AudioError) as excinfo:
        read_audio(base, "recordings/link.wav", max_bytes=LIMIT)

    assert excinfo.value.issue is AudioIssue.UNSAFE_PATH


def test_a_symlinked_directory_inside_the_base_is_unsafe(tmp_path: Path) -> None:
    base = _identical_pair(tmp_path)
    (base / "alias").symlink_to("recordings", target_is_directory=True)

    with pytest.raises(AudioError) as excinfo:
        read_audio(base, "alias/a.wav", max_bytes=LIMIT)

    assert excinfo.value.issue is AudioIssue.UNSAFE_PATH


@pytest.mark.parametrize("file", ["recordings/./a.wav", "recordings//a.wav", "./recordings/a.wav"])
def test_other_spellings_of_a_plain_path_are_read(tmp_path: Path, file: str) -> None:
    base = _identical_pair(tmp_path)

    assert read_audio(base, file, max_bytes=LIMIT) == b"synthetic"
