"""Task 3.1: the scripted fake speech-to-text provider (voxrelay.stt.fake)."""

import re
import threading
from uuid import UUID

import pytest

from voxrelay.queue.errors import TransientError
from voxrelay.stt.fake import FAKE_MODEL, FAKE_PROVIDER, SYNTHETIC_TEXT, FakeSTT
from voxrelay.stt.model import Segment, SttRequest, Transcript

AUDIO = b"synthetic-audio-bytes"
THREE = 3
TWO = 2
THREADS = 8
CALLS_PER_THREAD = 25


def _request(recording: int = 1, *, duration_s: float = 3.0) -> SttRequest:
    return SttRequest(UUID(int=recording), AUDIO, duration_s, "tr")


def _scripted(text: str) -> Transcript:
    return Transcript(
        text=text,
        segments=(Segment(start_s=0.0, end_s=1.0, text=text),),
        language="tr",
        duration_s=1.0,
    )


def test_fake_default_transcript() -> None:
    stt = FakeSTT()

    transcript = stt.transcribe(_request(duration_s=4.5))

    assert transcript.text == SYNTHETIC_TEXT
    assert [(s.start_s, s.end_s) for s in transcript.segments] == [(0.0, 4.5)]
    assert (transcript.language, transcript.duration_s) == ("tr", 4.5)
    assert (stt.provider, stt.model) == ("fake", "fake-stt-1")
    assert (FAKE_PROVIDER, FAKE_MODEL) == ("fake", "fake-stt-1")


def test_fake_script_then_default() -> None:
    scripted = _scripted("birinci")
    stt = FakeSTT([TransientError("http_503"), scripted])

    with pytest.raises(TransientError):
        stt.transcribe(_request())
    assert stt.transcribe(_request()) == scripted
    assert stt.transcribe(_request()).text == SYNTHETIC_TEXT
    assert stt.call_count() == THREE


def test_fake_counts_per_recording() -> None:
    stt = FakeSTT()

    for recording in (1, 1, 2):
        stt.transcribe(_request(recording))

    assert stt.call_count(UUID(int=1)) == TWO
    assert stt.call_count(UUID(int=2)) == 1
    assert stt.call_count(UUID(int=9)) == 0
    assert stt.call_count() == THREE
    assert [call.recording_id for call in stt.calls] == [UUID(int=1), UUID(int=1), UUID(int=2)]
    assert stt.calls[0].audio == AUDIO
    stt.calls.clear()
    assert stt.call_count() == THREE


def test_fake_on_call_runs_before_script() -> None:
    events: list[str] = []
    stt = FakeSTT([TransientError("http_503")], on_call=lambda request: events.append("hook"))

    with pytest.raises(TransientError):
        stt.transcribe(_request())

    assert events == ["hook"]
    assert stt.call_count() == 1


def test_fake_is_thread_safe() -> None:
    stt = FakeSTT()

    def hammer() -> None:
        for _ in range(CALLS_PER_THREAD):
            stt.transcribe(_request())

    threads = [threading.Thread(target=hammer) for _ in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert stt.call_count() == THREADS * CALLS_PER_THREAD


def test_synthetic_text_is_fictional() -> None:
    assert SYNTHETIC_TEXT.strip()
    assert re.search(r"\d{4,}", SYNTHETIC_TEXT) is None
