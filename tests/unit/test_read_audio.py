"""Task 3.1: `read_audio`, the guarded file read in front of the preflight (tmp files only)."""

import os
from pathlib import Path

import pytest

from tests.blocking import call_within
from voxrelay.steps.transcribe import DEFAULT_AUDIO_BASE_DIR, read_audio
from voxrelay.stt.audio import MAX_AUDIO_BYTES, AudioError, AudioIssue

DEADLINE_S = 5.0
LIMIT = 1_000


def _base(tmp_path: Path) -> Path:
    base = tmp_path / "base"
    (base / "recordings").mkdir(parents=True)
    return base


def _issue(base: Path, file: str, *, max_bytes: int = LIMIT) -> AudioIssue:
    with pytest.raises(AudioError) as excinfo:
        call_within(DEADLINE_S, lambda: read_audio(base, file, max_bytes=max_bytes))
    return excinfo.value.issue


def test_defaults_match_the_brief() -> None:
    assert Path("/app") == DEFAULT_AUDIO_BASE_DIR
    assert MAX_AUDIO_BYTES == 25_000_000  # noqa: PLR2004 - Groq's upload cap, strict reading


def test_reads_the_exact_bytes_up_to_and_including_the_limit(tmp_path: Path) -> None:
    base = _base(tmp_path)
    data = bytes(range(256)) * 3 + b"xy"
    (base / "recordings" / "a.wav").write_bytes(data)

    assert read_audio(base, "recordings/a.wav", max_bytes=len(data)) == data
    assert _issue(base, "recordings/a.wav", max_bytes=len(data) - 1) is AudioIssue.TOO_LARGE


def test_missing_file_and_directory_are_missing(tmp_path: Path) -> None:
    base = _base(tmp_path)
    (base / "recordings" / "dir.wav").mkdir()

    assert _issue(base, "recordings/absent.wav") is AudioIssue.MISSING
    assert _issue(base, "recordings/dir.wav") is AudioIssue.MISSING
    assert _issue(base, "recordings/absent/inside.wav") is AudioIssue.MISSING


def test_named_pipe_is_missing_and_never_blocks(tmp_path: Path) -> None:
    base = _base(tmp_path)
    os.mkfifo(base / "recordings" / "pipe.wav")

    assert _issue(base, "recordings/pipe.wav") is AudioIssue.MISSING


def test_escapes_and_symlinks_are_unsafe(tmp_path: Path) -> None:
    base = _base(tmp_path)
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"synthetic")
    (base / "recordings" / "link.wav").symlink_to(outside)

    assert _issue(base, "../outside.wav") is AudioIssue.UNSAFE_PATH
    assert _issue(base, "/etc/hostname") is AudioIssue.UNSAFE_PATH
    assert _issue(base, "recordings/link.wav") is AudioIssue.UNSAFE_PATH
