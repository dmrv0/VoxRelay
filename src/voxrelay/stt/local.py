"""Speech-to-text with faster-whisper on this machine (Task 3.2).

No key, no account, and no network call once the model is downloaded.

`faster-whisper` is an optional extra (`local-stt`, installed when the image is built with
`LOCAL_STT=1`), so it is imported only when the first recording is transcribed, never at import
time: the default image does not have it. The model is loaded once per process, on first use, under
a lock; with `HF_HOME` on a named volume it is downloaded once and survives restarts.

Failures map onto the queue's error classes with fixed messages (a library error's text is never
passed on):

- the package is missing: `permanent` `stt_provider_unavailable` (the image was built without the
  extra; retrying cannot help);
- the model cannot be loaded (download failed, disk full, offline): `transient`
  `stt_model_unavailable`, and the next call tries to load it again; a model name faster-whisper
  does not know (`ValueError`) is the same code but `permanent`: a retry cannot fix a name.

The transcript is the same shape the Groq provider returns: the stripped text, the timed segments
with their confidence figures, the requested language and the WAV header's duration.
"""

import io
import re
import threading
from collections.abc import Callable, Iterable
from typing import BinaryIO, Final, Protocol, cast

from voxrelay.queue.errors import PermanentError, TransientError
from voxrelay.stt.model import Segment, SttRequest, Transcript

# A size or model id such as `small` or `large-v3`: one lowercase path component, not a path (a
# leading dot would make `.` and `..` directories for the library), cut at 32 characters. `\Z`, not
# `$`: Python's `$` also matches before a trailing newline.
LOCAL_SIZE_RE: Final = re.compile(r"^[a-z0-9][a-z0-9.-]{0,31}\Z")
DEFAULT_SIZE: Final = "small"
BEAM_SIZE: Final = 5
_MODEL_PREFIX: Final = "faster-whisper/"
_MODEL_UNAVAILABLE: Final = "stt_model_unavailable"
_MODEL_NOT_LOADED: Final = "local model could not be loaded"


class WhisperSegmentLike(Protocol):
    """The fields of a faster-whisper segment this module reads (read-only)."""

    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def text(self) -> str: ...
    @property
    def no_speech_prob(self) -> float: ...
    @property
    def avg_logprob(self) -> float: ...


class WhisperModelLike(Protocol):
    """The slice of `faster_whisper.WhisperModel` used here, so tests need not import it."""

    def transcribe(
        self, audio: BinaryIO, *, language: str, beam_size: int
    ) -> tuple[Iterable[WhisperSegmentLike], object]: ...


type ModelFactory = Callable[[str], WhisperModelLike]


def default_model_factory(size: str) -> WhisperModelLike:
    """Load `faster_whisper.WhisperModel(size)` on the CPU with int8 weights (`ImportError` if the
    `local-stt` extra is not installed; the download, if any, happens here)."""
    import faster_whisper  # noqa: PLC0415 - optional extra, imported on first use only

    model = faster_whisper.WhisperModel(size, device="cpu", compute_type="int8")
    return cast("WhisperModelLike", model)


def _segment(piece: WhisperSegmentLike) -> Segment:
    return Segment(
        start_s=piece.start,
        end_s=piece.end,
        text=piece.text,
        no_speech_prob=piece.no_speech_prob,
        avg_logprob=piece.avg_logprob,
    )


class LocalSTT:
    """`SpeechToText` over a lazily loaded faster-whisper model of the given size."""

    def __init__(
        self, model_size: str = DEFAULT_SIZE, *, model_factory: ModelFactory = default_model_factory
    ) -> None:
        if LOCAL_SIZE_RE.match(model_size) is None:
            raise ValueError("invalid local model size")
        self._size = model_size
        self._factory = model_factory
        self._lock = threading.Lock()
        self._model: WhisperModelLike | None = None

    def __repr__(self) -> str:
        return f"LocalSTT(provider={self.provider!r}, model={self.model!r})"

    @property
    def provider(self) -> str:
        return "local"

    @property
    def model(self) -> str:
        return _MODEL_PREFIX + self._size

    def _loaded(self) -> WhisperModelLike:
        """The model, loaded by the first caller; a failed load is not remembered."""
        with self._lock:
            if self._model is None:
                self._model = self._load()
            return self._model

    def _load(self) -> WhisperModelLike:
        try:
            return self._factory(self._size)
        except ImportError:
            raise PermanentError("stt_provider_unavailable", "local stt not installed") from None
        except ValueError:  # faster-whisper: "Invalid model size": a retry cannot fix a bad name
            raise PermanentError(_MODEL_UNAVAILABLE, _MODEL_NOT_LOADED) from None
        except (OSError, RuntimeError):
            raise TransientError(_MODEL_UNAVAILABLE, _MODEL_NOT_LOADED) from None

    def transcribe(self, request: SttRequest) -> Transcript:
        """Transcribe `request.audio` here; the segments are consumed before this returns."""
        model = self._loaded()
        pieces, _info = model.transcribe(
            io.BytesIO(request.audio), language=request.language, beam_size=BEAM_SIZE
        )
        spoken = list(pieces)  # faster-whisper decodes lazily: finish inside the call
        return Transcript(
            text="".join(piece.text for piece in spoken).strip(),
            segments=tuple(_segment(piece) for piece in spoken),
            language=request.language,
            duration_s=request.duration_s,
        )
