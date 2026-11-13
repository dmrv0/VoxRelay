"""The normalized transcript and the `SpeechToText` protocol (pure, Task 3.1).

Every provider (the scripted fake now, Groq and local Whisper in 3.2) returns the same
`Transcript`: the text, the timed segments with the provider's confidence figures (Phase 4 uses
them to drop Whisper's hallucinations on silence) and the language that was asked for. What gets
encrypted into `transcripts.raw_ciphertext` is `transcript_to_bytes(transcript)`: canonical JSON,
versioned, so the same transcript always gives the same bytes and a later format can be told apart.

Text never leaks by accident: `repr` of the models and of `SttRequest` leaves out the text and the
audio, and validation errors hide their input. `transcript_from_bytes` raises a fixed message.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Final, Protocol, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

RAW_FORMAT_VERSION: Final = 1
# The `transcripts.language` CHECK, as a Python pattern (`\Z`: no trailing newline) and as the
# Rust-regex pattern pydantic takes (`\z`; also used for the manifest's `language`).
LANGUAGE_RE: Final = re.compile(r"^[A-Za-z-]{1,16}\Z")
LANGUAGE_PATTERN: Final = r"^[A-Za-z-]{1,16}\z"
# The `transcripts.provider` and `transcripts.model` CHECKs (a test compares them with the
# migration): a name the table would refuse must stop a worker before it makes a provider call.
PROVIDER_RE: Final = re.compile(r"^[a-z0-9_]{1,32}\Z")
MODEL_RE: Final = re.compile(r"^[A-Za-z0-9._:/-]{1,128}\Z")
_INVALID_RAW: Final = "invalid raw transcript"

_FROZEN = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True)


class Segment(BaseModel):
    """One timed piece of a transcript, in seconds from the start of the audio."""

    model_config = _FROZEN

    start_s: float = Field(ge=0)
    end_s: float = Field(ge=0)
    text: str = Field(repr=False)
    no_speech_prob: float | None = None
    avg_logprob: float | None = None

    @model_validator(mode="after")
    def _ends_after_it_starts(self) -> Self:
        if self.end_s < self.start_s:
            raise ValueError("segment ends before it starts")
        return self


class Transcript(BaseModel):
    """A provider's answer, normalized.

    `language` is the requested code, `duration_s` the audio's length (from its header).
    """

    model_config = _FROZEN

    text: str = Field(repr=False)
    segments: tuple[Segment, ...] = ()
    language: str = Field(pattern=LANGUAGE_PATTERN)
    duration_s: float = Field(ge=0)


def transcript_to_bytes(transcript: Transcript) -> bytes:
    """Canonical UTF-8 JSON of the transcript, `{"v": 1, ...}`: equal transcripts, equal bytes."""
    payload = {"v": RAW_FORMAT_VERSION, **transcript.model_dump(mode="json")}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return text.encode("utf-8")


def _parse_raw(data: bytes) -> Transcript | None:
    """The transcript, or `None` for anything that is not a version-1 payload."""
    try:
        parsed: Any = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict) or parsed.pop("v", None) != RAW_FORMAT_VERSION:
            return None
        return Transcript.model_validate(parsed)
    except ValueError:  # JSON, UTF-8 and pydantic validation errors are all ValueErrors
        return None  # the parser's error is dropped here: its `doc` attribute holds the text


def transcript_from_bytes(data: bytes) -> Transcript:
    """The inverse of `transcript_to_bytes`; any other input raises `ValueError`.

    The message is always `invalid raw transcript`. The error is raised outside the `except` that
    caught the parser's, so it has neither a cause nor a context: a `JSONDecodeError` keeps the
    whole document (the plaintext) in `.doc`, and must not hang off the exception we raise.
    """
    transcript = _parse_raw(data)
    if transcript is None:
        raise ValueError(_INVALID_RAW) from None
    return transcript


@dataclass(frozen=True)
class SttRequest:
    """One transcription request. The provider gets the verified bytes, never a path."""

    recording_id: UUID  # for tracing and the fake's call counter; never a cache key
    audio: bytes = field(repr=False)
    duration_s: float
    language: str


class SpeechToText(Protocol):
    """A speech-to-text provider. Failures it understands are raised as `StepError` subclasses."""

    @property
    def provider(self) -> str:
        """Short identifier stored with the transcript: `fake`, `groq` or `local`."""

    @property
    def model(self) -> str:
        """The model name stored with the transcript."""

    def transcribe(self, request: SttRequest) -> Transcript:
        """Transcribe `request.audio`; other errors become `unexpected_error`."""
