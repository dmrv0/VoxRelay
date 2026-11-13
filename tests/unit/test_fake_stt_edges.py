"""Reviewer fix 4 (3.1): the worker's fake provider does not retain the audio it was sent."""

from uuid import UUID

import pytest

from voxrelay.config import Settings
from voxrelay.steps import build_stt
from voxrelay.stt.fake import FakeSTT
from voxrelay.stt.model import SttRequest

AUDIO = b"AUDIOSENTINEL" + bytes(range(32))
RECORDING = UUID(int=1)
DURATION_S = 2.0


def _request() -> SttRequest:
    return SttRequest(RECORDING, AUDIO, DURATION_S, "tr")


def test_calls_keep_the_audio_by_default() -> None:
    stt = FakeSTT()

    stt.transcribe(_request())

    assert stt.calls[0].audio == AUDIO


def test_without_keep_audio_calls_keep_the_metadata_only() -> None:
    stt = FakeSTT(keep_audio=False)

    stt.transcribe(_request())

    (call,) = stt.calls
    assert call.audio == b""
    assert (call.recording_id, call.duration_s, call.language) == (RECORDING, DURATION_S, "tr")
    assert stt.call_count(RECORDING) == 1


def test_the_hook_and_the_transcript_still_see_the_audio() -> None:
    seen: list[bytes] = []
    stt = FakeSTT(keep_audio=False, on_call=lambda request: seen.append(request.audio))

    transcript = stt.transcribe(_request())

    assert seen == [AUDIO]
    assert transcript.duration_s == DURATION_S


def test_the_provider_built_for_the_worker_does_not_keep_audio(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    stt = build_stt(Settings(stt_provider="fake"))

    assert isinstance(stt, FakeSTT)
    stt.transcribe(_request())
    assert stt.calls[0].audio == b""
