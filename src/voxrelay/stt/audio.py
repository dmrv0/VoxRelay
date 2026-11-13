"""WAV inspection and the audio preflight (pure: bytes in, verdict out; Task 3.1).

A recording is checked before any speech-to-text call so that a file that cannot be transcribed
fails once, visibly and as `permanent`, instead of burning retries and quota. The checks are
generic, nothing is keyed on a recording id:

- the file must be the one that was ingested (size and SHA-256 equal the ingest baseline);
- it must be a RIFF/WAVE file with uncompressed PCM (format 1, or `WAVE_FORMAT_EXTENSIBLE` whose
  sub-format is PCM) and a sane `fmt ` chunk;
- the `data` chunk must fit in the file: a header that declares more audio than the file holds is a
  truncated recording (`audio_truncated`), however the file was cut.

Codes and messages are constants: no duration, path, size or hash ever goes into an error. This
module imports no I/O library (a test checks that); reading the file is `voxrelay.steps.transcribe`.
"""

import hashlib
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final

from voxrelay.queue.errors import PermanentError

MAX_AUDIO_BYTES: Final = 25_000_000  # Groq's free-tier upload cap, read strictly (not 25 MiB)
# The `transcripts.duration_s` CHECK. Nothing within the upload cap is that long unless the header
# claims an absurd sample rate; such a header is malformed, not a long recording.
MAX_DURATION_S: Final = 86_400.0

_RIFF_HEADER_BYTES: Final = 12
_CHUNK_HEADER_BYTES: Final = 8
_FMT_MIN_BYTES: Final = 16
_FMT_EXTENSIBLE_BYTES: Final = 40
_PCM: Final = 1
_EXTENSIBLE: Final = 0xFFFE
# The tail of the sub-format GUID that every `KSDATAFORMAT_SUBTYPE_*` shares; the first two bytes
# of the GUID are the format code (1 = PCM).
_GUID_TAIL: Final = b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_PCM_BITS: Final = frozenset({8, 16, 24, 32})
_BITS_PER_BYTE: Final = 8


class AudioIssue(StrEnum):
    """Why a recording cannot be sent to speech-to-text. The values are the job error codes."""

    MISSING = "audio_missing"
    CHANGED = "audio_changed"
    TOO_LARGE = "audio_too_large"
    UNSAFE_PATH = "audio_unsafe_path"
    UNSUPPORTED = "audio_unsupported"
    INVALID = "audio_invalid"
    TRUNCATED = "audio_truncated"
    EMPTY = "audio_empty"


ISSUE_MESSAGES: Final[Mapping[AudioIssue, str]] = MappingProxyType(
    {
        AudioIssue.MISSING: "audio file missing",
        AudioIssue.CHANGED: "audio differs from ingest",
        AudioIssue.TOO_LARGE: "audio above upload limit",
        AudioIssue.UNSAFE_PATH: "audio path not allowed",
        AudioIssue.UNSUPPORTED: "not a pcm wav file",
        AudioIssue.INVALID: "malformed wav header",
        AudioIssue.TRUNCATED: "declared audio exceeds file size",
        AudioIssue.EMPTY: "wav has no audio data",
    }
)


class AudioError(Exception):
    """A recording failed the preflight. `str(exc)` is the issue's code, nothing else."""

    def __init__(self, issue: AudioIssue) -> None:
        super().__init__(issue.value)
        self.issue = issue

    def to_step_error(self) -> PermanentError:
        """The permanent step error the worker stores: the issue's code and its constant message."""
        return PermanentError(self.issue.value, ISSUE_MESSAGES[self.issue])


@dataclass(frozen=True)
class WavInfo:
    """What the header says about the audio (and where the samples start in the file)."""

    audio_format: int
    channels: int
    sample_rate: int
    bits_per_sample: int
    block_align: int
    data_offset: int
    data_bytes: int

    @property
    def duration_s(self) -> float:
        """Seconds of audio the `data` chunk holds."""
        return self.data_bytes / (self.sample_rate * self.block_align)


@dataclass(frozen=True)
class _Format:
    """The checked fields of a `fmt ` chunk."""

    audio_format: int
    channels: int
    sample_rate: int
    bits_per_sample: int
    block_align: int


def _effective_format(payload: bytes, audio_format: int) -> int:
    """The format code, looking through `WAVE_FORMAT_EXTENSIBLE` to its sub-format."""
    if audio_format != _EXTENSIBLE:
        return audio_format
    if len(payload) < _FMT_EXTENSIBLE_BYTES:
        raise AudioError(AudioIssue.INVALID)
    guid = payload[24:_FMT_EXTENSIBLE_BYTES]
    if guid[2:] != _GUID_TAIL:
        raise AudioError(AudioIssue.UNSUPPORTED)
    return int.from_bytes(guid[:2], "little")


def _parse_fmt(payload: bytes) -> _Format:
    if len(payload) < _FMT_MIN_BYTES:
        raise AudioError(AudioIssue.INVALID)
    code, channels, sample_rate, _byte_rate, block_align, bits = struct.unpack_from(
        "<HHIIHH", payload
    )
    if _effective_format(payload, code) != _PCM:
        raise AudioError(AudioIssue.UNSUPPORTED)
    plausible = (
        channels >= 1
        and sample_rate >= 1
        and bits in _PCM_BITS
        and block_align == channels * bits // _BITS_PER_BYTE
    )
    if not plausible:
        raise AudioError(AudioIssue.INVALID)
    return _Format(_PCM, channels, sample_rate, bits, block_align)


def _check_container(data: bytes) -> None:
    if len(data) < _RIFF_HEADER_BYTES:
        raise AudioError(AudioIssue.INVALID)
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioError(AudioIssue.UNSUPPORTED)


def _chunks(data: bytes) -> Iterator[tuple[bytes, int, int]]:
    """Yield `(id, body offset, size)` of each chunk; one that runs past the end is truncated."""
    offset = _RIFF_HEADER_BYTES
    while offset + _CHUNK_HEADER_BYTES <= len(data):
        (size,) = struct.unpack_from("<I", data, offset + 4)
        body = offset + _CHUNK_HEADER_BYTES
        if body + size > len(data):
            raise AudioError(AudioIssue.TRUNCATED)
        yield data[offset : offset + 4], body, size
        offset = body + size + (size & 1)  # chunks are padded to an even size


def _info(fmt: _Format, data_offset: int, data_bytes: int) -> WavInfo:
    info = WavInfo(
        fmt.audio_format,
        fmt.channels,
        fmt.sample_rate,
        fmt.bits_per_sample,
        fmt.block_align,
        data_offset,
        data_bytes,
    )
    if info.duration_s > MAX_DURATION_S:
        raise AudioError(AudioIssue.INVALID)
    return info


def inspect_wav(data: bytes) -> WavInfo:
    """Read a PCM WAV's header; `AudioError` says what is wrong with anything else.

    Chunk order is free except that `fmt ` must come before `data`; unknown chunks are skipped and
    anything after the `data` chunk is ignored.
    """
    _check_container(data)
    fmt: _Format | None = None
    for chunk_id, body, size in _chunks(data):
        if chunk_id == b"fmt ":
            fmt = _parse_fmt(data[body : body + size])
        elif chunk_id == b"data":
            if fmt is None:
                raise AudioError(AudioIssue.INVALID)
            if size == 0:
                raise AudioError(AudioIssue.EMPTY)
            return _info(fmt, body, size)
    raise AudioError(AudioIssue.INVALID)


def preflight(data: bytes, *, expected_sha256: str, expected_size: int) -> WavInfo:
    """Check `data` is the file that was ingested, then inspect it.

    `CHANGED` if the size or the SHA-256 differs from the ingest baseline (checked first: a changed
    file is not worth inspecting); otherwise whatever `inspect_wav` finds.
    """
    if len(data) != expected_size or hashlib.sha256(data).hexdigest() != expected_sha256:
        raise AudioError(AudioIssue.CHANGED)
    return inspect_wav(data)
