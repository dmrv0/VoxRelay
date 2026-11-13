"""Task 3.1 (builder): the remaining `inspect_wav` branches the acceptance tests leave open."""

import pytest

from tests.fakes.wav import EXTENSIBLE, PCM_SUBFORMAT, chunk, fmt_payload, riff, wav_bytes
from voxrelay.stt.audio import MAX_DURATION_S, AudioError, AudioIssue, inspect_wav

DATA = chunk(b"data", bytes(1_000))
SHORT_EXTENSIBLE_BYTES = 30
ONE_HZ = 1


def _issue(data: bytes) -> AudioIssue:
    with pytest.raises(AudioError) as excinfo:
        inspect_wav(data)
    return excinfo.value.issue


def test_extensible_header_cut_before_its_sub_format_is_invalid() -> None:
    cut = fmt_payload(audio_format=EXTENSIBLE)[:SHORT_EXTENSIBLE_BYTES]

    assert _issue(riff(chunk(b"fmt ", cut), DATA)) is AudioIssue.INVALID


def test_extensible_with_a_foreign_sub_format_guid_is_unsupported() -> None:
    foreign = PCM_SUBFORMAT[:2] + bytes(14)  # PCM code, but not the standard GUID tail

    data = riff(
        chunk(b"fmt ", fmt_payload(audio_format=EXTENSIBLE, extensible_subformat=foreign)), DATA
    )

    assert _issue(data) is AudioIssue.UNSUPPORTED


def test_duration_cap_is_inclusive() -> None:
    at_cap = wav_bytes(channels=1, sample_rate=ONE_HZ, seconds=MAX_DURATION_S)
    above = wav_bytes(channels=1, sample_rate=ONE_HZ, seconds=MAX_DURATION_S + 1)

    assert inspect_wav(at_cap).duration_s == MAX_DURATION_S
    assert _issue(above) is AudioIssue.INVALID
