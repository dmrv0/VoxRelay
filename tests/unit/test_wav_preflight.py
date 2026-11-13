"""Task 3.1: WAV inspection and the audio preflight (voxrelay.stt.audio), pure and byte-exact."""

import ast
import hashlib

import pytest

from tests.fakes.wav import (
    FLOAT_SUBFORMAT,
    chunk,
    fmt_payload,
    riff,
    wav_bytes,
)
from tests.support import REPO_ROOT
from voxrelay.queue.errors import PermanentError
from voxrelay.queue.model import ERROR_CODE_RE
from voxrelay.stt.audio import (
    ISSUE_MESSAGES,
    AudioError,
    AudioIssue,
    WavInfo,
    inspect_wav,
    preflight,
)

DATA_ONE_SECOND = 32_000
FLOAT_FORMAT = 3
HEADER_BYTES = 44
THREE_SECONDS_BYTES = 96_000
THREE_SECONDS = 3.0
STEREO_ALIGN = 4
MAX_MESSAGE = 200


def _issue(data: bytes) -> AudioIssue:
    with pytest.raises(AudioError) as excinfo:
        inspect_wav(data)
    return excinfo.value.issue


def test_inspect_valid_stereo_8k() -> None:
    info = inspect_wav(wav_bytes(seconds=3.0))

    assert (info.channels, info.sample_rate, info.bits_per_sample) == (2, 8000, 16)
    assert info.audio_format == 1
    assert info.block_align == STEREO_ALIGN
    assert info.data_offset == HEADER_BYTES
    assert info.data_bytes == THREE_SECONDS_BYTES
    assert info.duration_s == THREE_SECONDS
    assert isinstance(info, WavInfo)


def test_call_005_style_header_is_truncated() -> None:
    data = wav_bytes(declared_data_bytes=5_073_920, total_bytes=2_048)

    assert _issue(data) is AudioIssue.TRUNCATED


def test_truncation_boundary() -> None:
    declared = DATA_ONE_SECOND
    short = wav_bytes(declared_data_bytes=declared, total_bytes=44 + declared - 1)
    exact = wav_bytes(declared_data_bytes=declared, total_bytes=44 + declared)
    trailing = exact + chunk(b"LIST", b"x" * 10)

    assert _issue(short) is AudioIssue.TRUNCATED
    assert inspect_wav(exact).data_bytes == declared
    assert inspect_wav(trailing).data_bytes == declared


def test_short_or_foreign_container() -> None:
    assert _issue(b"") is AudioIssue.INVALID
    assert _issue(b"RIFF\x00\x00\x00\x00WAV") is AudioIssue.INVALID
    assert _issue(b"ID3" + bytes(60)) is AudioIssue.UNSUPPORTED
    assert _issue(riff(chunk(b"LIST", bytes(8)), form=b"AVI ")) is AudioIssue.UNSUPPORTED


@pytest.mark.parametrize("audio_format", [3, 85])
def test_non_pcm_is_unsupported(audio_format: int) -> None:
    bits = 32 if audio_format == FLOAT_FORMAT else 16

    assert _issue(wav_bytes(audio_format=audio_format, bits=bits)) is AudioIssue.UNSUPPORTED


def test_extensible_pcm_is_accepted_and_extensible_float_is_not() -> None:
    assert inspect_wav(wav_bytes(audio_format=0xFFFE)).data_bytes == DATA_ONE_SECOND
    float_file = wav_bytes(audio_format=0xFFFE, bits=32, extensible_subformat=FLOAT_SUBFORMAT)

    assert _issue(float_file) is AudioIssue.UNSUPPORTED


def _data_before_fmt() -> bytes:
    return riff(chunk(b"data", bytes(100)), chunk(b"fmt ", fmt_payload()))


def _no_data_chunk() -> bytes:
    return riff(chunk(b"fmt ", fmt_payload()))


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(_data_before_fmt(), id="data-before-fmt"),
        pytest.param(wav_bytes(fmt_size=14), id="short-fmt"),
        pytest.param(wav_bytes(channels=0), id="zero-channels"),
        pytest.param(wav_bytes(sample_rate=0), id="zero-rate"),
        pytest.param(wav_bytes(bits=12), id="12-bits"),
        pytest.param(wav_bytes(block_align=3), id="bad-block-align"),
        pytest.param(_no_data_chunk(), id="no-data-chunk"),
    ],
)
def test_malformed_fmt_is_invalid(data: bytes) -> None:
    assert _issue(data) is AudioIssue.INVALID


def test_chunk_past_eof_is_truncated() -> None:
    data = wav_bytes(chunks_before_data=[(b"LIST", bytes(10_000))], total_bytes=200)

    assert _issue(data) is AudioIssue.TRUNCATED


def test_odd_chunk_is_padded() -> None:
    after_fmt = wav_bytes(chunks_before_data=[(b"LIST", b"abc")])
    before_fmt = riff(
        chunk(b"LIST", b"abc"),
        chunk(b"fmt ", fmt_payload()),
        chunk(b"data", bytes(DATA_ONE_SECOND)),
    )

    assert inspect_wav(after_fmt).data_bytes == DATA_ONE_SECOND
    assert inspect_wav(before_fmt).data_bytes == DATA_ONE_SECOND


def test_empty_data_is_empty() -> None:
    assert _issue(wav_bytes(seconds=0.0)) is AudioIssue.EMPTY


def test_preflight_detects_changed_file() -> None:
    data = wav_bytes(seconds=1.0)
    digest = hashlib.sha256(data).hexdigest()
    flipped = data[:-1] + b"\x01"
    garbage = b"not a wav file at all" + bytes(40)

    assert preflight(data, expected_sha256=digest, expected_size=len(data)) == inspect_wav(data)
    for candidate, size in (
        (data, len(data) + 1),
        (flipped, len(data)),
        (data + b"\x00", len(data)),
        (garbage, len(data)),
    ):
        with pytest.raises(AudioError) as excinfo:
            preflight(candidate, expected_sha256=digest, expected_size=size)
        assert excinfo.value.issue is AudioIssue.CHANGED


def test_preflight_inspects_after_the_integrity_check() -> None:
    data = wav_bytes(declared_data_bytes=5_073_920, total_bytes=2_048)
    digest = hashlib.sha256(data).hexdigest()

    with pytest.raises(AudioError) as excinfo:
        preflight(data, expected_sha256=digest, expected_size=len(data))

    assert excinfo.value.issue is AudioIssue.TRUNCATED


def test_issue_codes_and_messages_are_constants() -> None:
    assert {issue.value for issue in AudioIssue} == {
        "audio_missing",
        "audio_changed",
        "audio_too_large",
        "audio_unsafe_path",
        "audio_unsupported",
        "audio_invalid",
        "audio_truncated",
        "audio_empty",
    }
    assert ISSUE_MESSAGES[AudioIssue.TRUNCATED] == "declared audio exceeds file size"
    assert ISSUE_MESSAGES[AudioIssue.MISSING] == "audio file missing"
    assert ISSUE_MESSAGES[AudioIssue.CHANGED] == "audio differs from ingest"
    assert ISSUE_MESSAGES[AudioIssue.TOO_LARGE] == "audio above upload limit"
    assert ISSUE_MESSAGES[AudioIssue.UNSAFE_PATH] == "audio path not allowed"
    assert ISSUE_MESSAGES[AudioIssue.UNSUPPORTED] == "not a pcm wav file"
    assert ISSUE_MESSAGES[AudioIssue.INVALID] == "malformed wav header"
    assert ISSUE_MESSAGES[AudioIssue.EMPTY] == "wav has no audio data"
    for issue in AudioIssue:
        assert ERROR_CODE_RE.match(issue.value)
        assert len(ISSUE_MESSAGES[issue]) <= MAX_MESSAGE
        error = AudioError(issue).to_step_error()
        assert isinstance(error, PermanentError)
        assert (error.error.code, error.error.message) == (issue.value, ISSUE_MESSAGES[issue])
        assert str(AudioError(issue)) == issue.value


def test_audio_module_is_pure() -> None:
    source = (REPO_ROOT / "src" / "voxrelay" / "stt" / "audio.py").read_text(encoding="utf-8")
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])

    assert imported.isdisjoint({"psycopg", "httpx", "os", "socket"})
