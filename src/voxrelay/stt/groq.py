"""Speech-to-text through Groq's OpenAI-compatible Whisper endpoint (Task 3.2).

One request per recording: the verified WAV bytes, unchanged and stereo (Groq downmixes), with
`language` from the recording and `response_format=verbose_json` so the segments and their
confidence figures come back (Phase 4 drops Whisper's hallucinations with them). The upload's file
name is the constant `audio.wav`: no recording id, external id or path leaves the process.

Failures are mapped onto the queue's error classes (`voxrelay.httpx_errors`) and carry only status
numbers and fixed codes, never anything the provider sent:

- a missing key, or one that cannot be an HTTP header value (a trailing space, CR or newline from
  a pasted `.env` line, a non-ASCII character, more than 512 characters), is `permanent` `auth` and
  **no request is sent** (every job then fails visibly, and `reprocess` fixes them once the key is
  set, the same path as a revoked key). The check matters: h11 and the codecs quote the whole
  `Authorization` header in their error text, which would carry the key out in an exception;
- 429 is `rate_limited` and honours `retry-after`; 401/403 `permanent` `auth`; 408/5xx
  `transient`; other 4xx `permanent`; a status that is neither 200 nor an error (204, a redirect:
  redirects are not followed) `permanent` `stt_bad_response`;
- transport failures are `transient` (a transcription can be resent: its only side effect is
  quota); an httpx error outside the table propagates as a *fresh* exception of the same type with
  a fixed message: the original carries the request (so the `Authorization` header) and h11's
  text, and neither may leave this module. No raised error has a cause or a context;
- a 200 body that is not the expected JSON is `permanent` `stt_bad_response`: the API is stable, so
  a broken body is a contract change a retry will not fix, and each retry would spend quota.

The key is a `SecretStr` until the `Authorization` header is built for one call; `repr` shows the
provider and model only. The provider's `language` and `duration` are ignored: the transcript
carries the requested language and the WAV header's duration (Task 3.1).
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError

from voxrelay.groq_common import GROQ_BASE_URL, groq_key_usable
from voxrelay.httpx_errors import status_step_error, transport_step_error
from voxrelay.queue.errors import PermanentError
from voxrelay.stt.model import Segment, SttRequest, Transcript

TRANSCRIPTIONS_PATH: Final = "/audio/transcriptions"
UPLOAD_FILENAME: Final = "audio.wav"
# `GROQ_BASE_URL` moved to `voxrelay.groq_common` and stays importable from here.
__all__ = ["GROQ_BASE_URL", "GroqSTT"]

DEFAULT_MODEL: Final = "whisper-large-v3"
# Uploading the largest recording (13.5 MB) must not be cut short; Groq usually answers in seconds.
# The job's lease (30 s, beaten every 10 s by its own thread) does not depend on these.
DEFAULT_TIMEOUT: Final = httpx.Timeout(connect=10.0, read=120.0, write=120.0, pool=10.0)
BAD_RESPONSE_CODE: Final = "stt_bad_response"
_BAD_RESPONSE_MESSAGE: Final = "unexpected stt response"
_UNEXPECTED_TRANSPORT_MESSAGE: Final = "unexpected stt transport error"
_HTTP_OK: Final = 200
_FIRST_ERROR_STATUS: Final = 400
_LAST_ERROR_STATUS: Final = 599

_WIRE = ConfigDict(extra="ignore", hide_input_in_errors=True)


class _WireSegment(BaseModel):
    """One `segments[]` entry of a `verbose_json` answer; unknown keys are ignored."""

    model_config = _WIRE

    start: float
    end: float
    text: str
    no_speech_prob: float | None = None
    avg_logprob: float | None = None


class _WireResponse(BaseModel):
    """The `verbose_json` answer. An empty `text` with no segments is a valid transcript."""

    model_config = _WIRE

    text: str
    segments: list[_WireSegment] = []


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _bad_response() -> PermanentError:
    return PermanentError(BAD_RESPONSE_CODE, _BAD_RESPONSE_MESSAGE)


def _parse(content: bytes, request: SttRequest) -> Transcript | None:
    """The normalized transcript, or `None` for any body that is not a valid answer.

    Validation errors are dropped here, not chained: with a hostile or broken body they could
    describe it, and the caller raises its own fixed error outside this `except`.
    """
    try:
        wire = _WireResponse.model_validate_json(content)
        segments = tuple(
            Segment(
                start_s=item.start,
                end_s=item.end,
                text=item.text,
                no_speech_prob=item.no_speech_prob,
                avg_logprob=item.avg_logprob,
            )
            for item in wire.segments
        )
        return Transcript(
            text=wire.text.strip(),
            segments=segments,
            language=request.language,
            duration_s=request.duration_s,
        )
    except ValidationError:
        return None


class GroqSTT:
    """`SpeechToText` over Groq's `/audio/transcriptions`; no request is made at construction."""

    def __init__(  # noqa: PLR0913 - the injectable edges (transport, timeout, clock) are keyword-only
        self,
        api_key: SecretStr | None,
        model: str = DEFAULT_MODEL,
        *,
        base_url: str = GROQ_BASE_URL,
        transport: httpx.BaseTransport | None = None,
        timeout: httpx.Timeout = DEFAULT_TIMEOUT,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._api_key = api_key
        self._key_is_usable = groq_key_usable(api_key)
        self._model = model
        self._clock = clock
        self._client = httpx.Client(
            base_url=base_url, transport=transport, timeout=timeout, follow_redirects=False
        )

    def __repr__(self) -> str:
        return f"GroqSTT(provider={self.provider!r}, model={self._model!r})"

    @property
    def provider(self) -> str:
        return "groq"

    @property
    def model(self) -> str:
        return self._model

    def close(self) -> None:
        """Release the HTTP connection pool."""
        self._client.close()

    def transcribe(self, request: SttRequest) -> Transcript:
        """Upload `request.audio` and return the transcript; every failure is a `StepError`."""
        if self._api_key is None:
            raise PermanentError("auth", "stt api key not set")
        if not self._key_is_usable:
            raise PermanentError("auth", "stt api key invalid")
        response = self._post(self._api_key, request)
        status = response.status_code
        if _FIRST_ERROR_STATUS <= status <= _LAST_ERROR_STATUS:
            raise status_step_error(response, self._clock())
        transcript = _parse(response.content, request) if status == _HTTP_OK else None
        if transcript is None:  # a body that is not the answer, or a status that is not 200
            raise _bad_response() from None
        return transcript

    def _post(self, api_key: SecretStr, request: SttRequest) -> httpx.Response:
        """Send the upload; a transport failure we model becomes a `transient` `StepError`.

        Whatever httpx raises is replaced, not re-raised, and the replacement is raised after the
        `except` block: the original holds the request and its headers (the key), and as a `cause`
        or `context` it would travel with ours.
        """
        try:
            return self._client.post(
                TRANSCRIPTIONS_PATH,
                headers={"Authorization": f"Bearer {api_key.get_secret_value()}"},
                data={
                    "model": self._model,
                    "language": request.language,
                    "response_format": "verbose_json",
                    "temperature": "0",
                },
                files={"file": (UPLOAD_FILENAME, request.audio, "audio/wav")},
            )
        except httpx.HTTPError as exc:
            step_error = (
                transport_step_error(exc, is_write=False)
                if isinstance(exc, httpx.TransportError)
                else None
            )
            error_type = type(exc)
        if step_error is not None:
            raise step_error from None
        raise error_type(_UNEXPECTED_TRANSPORT_MESSAGE) from None
