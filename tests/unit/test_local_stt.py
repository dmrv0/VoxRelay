"""Task 3.2: `LocalSTT` with an injected model factory (`faster_whisper` is never imported)."""

import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import BinaryIO
from uuid import UUID

import pytest

from tests.fakes.wav import wav_bytes
from voxrelay.queue.errors import PermanentError, TransientError
from voxrelay.stt.local import LocalSTT, WhisperModelLike, WhisperSegmentLike
from voxrelay.stt.model import SttRequest

REQUEST = SttRequest(UUID(int=3), wav_bytes(seconds=1.0), 1.0, "tr")
THREADS = 4
SLOW_LOAD_S = 0.2
JOIN_S = 10.0
TWO_SEGMENTS = 2


@dataclass
class FakeSegment:
    start: float
    end: float
    text: str
    no_speech_prob: float = 0.02
    avg_logprob: float = -0.1


@dataclass
class FakeModel:
    segments: list[FakeSegment] = field(default_factory=list)
    seen: list[tuple[bytes, str, int]] = field(default_factory=list)

    def transcribe(
        self, audio: BinaryIO, *, language: str, beam_size: int
    ) -> tuple[Iterable[WhisperSegmentLike], object]:
        self.seen.append((audio.read(), language, beam_size))
        return iter(self.segments), object()


class Factory:
    """A model factory that records its calls and can be told to fail first."""

    def __init__(self, model: FakeModel, *, failures: list[Exception] | None = None) -> None:
        self.model = model
        self.failures = failures or []
        self.sizes: list[str] = []

    def __call__(self, size: str) -> WhisperModelLike:
        self.sizes.append(size)
        if self.failures:
            raise self.failures.pop(0)
        return self.model


def test_local_lazy_load_once() -> None:
    factory = Factory(FakeModel())
    stt = LocalSTT("small", model_factory=factory)
    assert factory.sizes == []

    stt.transcribe(REQUEST)
    stt.transcribe(REQUEST)

    assert factory.sizes == ["small"]
    assert (stt.provider, stt.model) == ("local", "faster-whisper/small")


def test_local_loads_once_even_when_called_concurrently() -> None:
    class SlowFactory(Factory):
        def __call__(self, size: str) -> WhisperModelLike:
            time.sleep(SLOW_LOAD_S)
            return super().__call__(size)

    factory = SlowFactory(FakeModel())
    stt = LocalSTT("small", model_factory=factory)
    threads = [threading.Thread(target=stt.transcribe, args=(REQUEST,)) for _ in range(THREADS)]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=JOIN_S)

    assert factory.sizes == ["small"]


def test_local_passes_bytes_and_language() -> None:
    model = FakeModel()

    LocalSTT("small", model_factory=Factory(model)).transcribe(REQUEST)

    assert model.seen == [(REQUEST.audio, "tr", 5)]


def test_local_maps_segments() -> None:
    model = FakeModel(
        [FakeSegment(0.0, 0.5, " Merhaba", 0.1, -0.3), FakeSegment(0.5, 1.0, " dünya")]
    )

    transcript = LocalSTT("small", model_factory=Factory(model)).transcribe(REQUEST)

    assert transcript.text == "Merhaba dünya"
    assert len(transcript.segments) == TWO_SEGMENTS
    first = transcript.segments[0]
    assert (first.start_s, first.end_s) == (0.0, 0.5)
    assert (first.no_speech_prob, first.avg_logprob) == (0.1, -0.3)
    assert transcript.segments[1].end_s == 1.0
    assert (transcript.language, transcript.duration_s) == ("tr", 1.0)


def test_local_without_segments_is_an_empty_transcript() -> None:
    transcript = LocalSTT("small", model_factory=Factory(FakeModel())).transcribe(REQUEST)

    assert (transcript.text, transcript.segments) == ("", ())


def test_local_missing_package_is_permanent() -> None:
    stt = LocalSTT("small", model_factory=Factory(FakeModel(), failures=[ImportError("x")]))

    with pytest.raises(PermanentError) as excinfo:
        stt.transcribe(REQUEST)

    assert excinfo.value.error.code == "stt_provider_unavailable"


@pytest.mark.parametrize("failure", [OSError("disk"), RuntimeError("download")])
def test_local_load_failure_is_transient_and_retried(failure: Exception) -> None:
    factory = Factory(FakeModel([FakeSegment(0.0, 1.0, " tamam")]), failures=[failure])
    stt = LocalSTT("small", model_factory=factory)

    with pytest.raises(TransientError) as excinfo:
        stt.transcribe(REQUEST)
    transcript = stt.transcribe(REQUEST)

    assert excinfo.value.error.code == "stt_model_unavailable"
    assert transcript.text == "tamam"
    assert factory.sizes == ["small", "small"]


@pytest.mark.parametrize("size", ["../x", "", "Small Model"])
def test_local_rejects_bad_size(size: str) -> None:
    with pytest.raises(ValueError):
        LocalSTT(size)


def test_local_accepts_the_documented_sizes() -> None:
    for size in ("small", "large-v3", "tiny.en"):
        assert LocalSTT(size, model_factory=Factory(FakeModel())).model == f"faster-whisper/{size}"
