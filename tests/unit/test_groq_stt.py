"""Task 3.2: `GroqSTT` against `httpx.MockTransport` (fake key, no network)."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any
from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr

from tests.fakes.groq_http import KEY, TRANSCRIPTIONS_URL, Recorder, multipart_parts
from tests.fakes.wav import wav_bytes
from voxrelay.queue.errors import PermanentError, RateLimitedError, TransientError
from voxrelay.stt.groq import (
    DEFAULT_TIMEOUT,
    GROQ_BASE_URL,
    TRANSCRIPTIONS_PATH,
    UPLOAD_FILENAME,
    GroqSTT,
)
from voxrelay.stt.model import SttRequest, Transcript

MARKER = "SENTETIKMARKERQX"
NOW = datetime(2027, 3, 17, 12, 0, tzinfo=UTC)
REQUEST = SttRequest(UUID(int=7), wav_bytes(seconds=2.0), 2.0, "tr")
HINT_S = 12.0
TWO_MINUTES_S = 120.0
TWO_SEGMENTS = 2


def _clock() -> datetime:
    return NOW


def _stt(recorder: Recorder, key: str | None = KEY) -> GroqSTT:
    return GroqSTT(
        SecretStr(key) if key is not None else None,
        transport=recorder.transport(),
        clock=_clock,
    )


def _reply(status: int, **kwargs: Any) -> httpx.Response:
    return httpx.Response(status, **kwargs)


def test_constants_follow_the_brief() -> None:
    assert GROQ_BASE_URL + TRANSCRIPTIONS_PATH == TRANSCRIPTIONS_URL
    assert UPLOAD_FILENAME == "audio.wav"


def test_groq_request_shape() -> None:
    recorder = Recorder()

    _stt(recorder).transcribe(REQUEST)

    (sent,) = recorder.requests
    assert sent.method == "POST"
    assert str(sent.url) == TRANSCRIPTIONS_URL
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    parts = multipart_parts(sent)
    assert parts["model"].value == b"whisper-large-v3"
    assert parts["language"].value == b"tr"
    assert parts["response_format"].value == b"verbose_json"
    assert float(parts["temperature"].value) == 0.0
    assert "prompt" not in parts
    upload = parts["file"]
    assert (upload.filename, upload.content_type) == ("audio.wav", "audio/wav")
    assert upload.value == REQUEST.audio
    assert str(REQUEST.recording_id).encode() not in sent.content


def test_groq_uses_the_configured_model() -> None:
    recorder = Recorder()
    stt = GroqSTT(
        SecretStr(KEY), "whisper-large-v3-turbo", transport=recorder.transport(), clock=_clock
    )

    stt.transcribe(REQUEST)

    assert multipart_parts(recorder.requests[0])["model"].value == b"whisper-large-v3-turbo"
    assert stt.model == "whisper-large-v3-turbo"


def test_groq_parses_verbose_json() -> None:
    body = {
        "text": " Merhaba dünya",
        "language": "turkish",
        "duration": 9.9,
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 1.5,
                "text": " Merhaba",
                "no_speech_prob": 0.01,
                "avg_logprob": -0.2,
                "tokens": [1],
            },
            {"id": 1, "start": 1.5, "end": 2.0, "text": " dünya", "tokens": [2]},
        ],
    }
    stt = _stt(Recorder(default=_reply(200, json=body)))

    transcript = stt.transcribe(REQUEST)

    assert isinstance(transcript, Transcript)
    assert transcript.text.strip() == "Merhaba dünya"
    assert len(transcript.segments) == TWO_SEGMENTS
    first = transcript.segments[0]
    assert (first.start_s, first.end_s) == (0.0, 1.5)
    assert (first.no_speech_prob, first.avg_logprob) == (0.01, -0.2)
    assert transcript.segments[1].no_speech_prob is None
    assert transcript.language == "tr"
    assert (
        transcript.duration_s == REQUEST.duration_s
    )  # the request's (WAV header), not the provider's 9.9
    assert (stt.provider, stt.model) == ("groq", "whisper-large-v3")


def test_groq_empty_transcript_is_valid() -> None:
    stt = _stt(Recorder(default=_reply(200, json={"text": "", "segments": []})))

    transcript = stt.transcribe(REQUEST)

    assert (transcript.text, transcript.segments) == ("", ())


def test_groq_rate_limited_honours_retry_after() -> None:
    in_two_minutes = format_datetime(NOW + timedelta(seconds=TWO_MINUTES_S), usegmt=True)
    cases = [
        ({"retry-after": "12"}, HINT_S),
        ({"retry-after": in_two_minutes}, TWO_MINUTES_S),
        ({}, None),
    ]

    for headers, expected in cases:
        stt = _stt(Recorder(default=_reply(429, headers=headers)))
        with pytest.raises(RateLimitedError) as excinfo:
            stt.transcribe(REQUEST)
        assert excinfo.value.error.code == "http_429"
        assert excinfo.value.error.retry_after_s == expected


@pytest.mark.parametrize("status", [401, 403])
def test_groq_auth_is_permanent(status: int) -> None:
    stt = _stt(Recorder(default=_reply(status)))

    with pytest.raises(PermanentError) as excinfo:
        stt.transcribe(REQUEST)

    assert excinfo.value.error.code == "auth"


@pytest.mark.parametrize("status", [500, 502, 503, 408])
def test_groq_server_statuses_are_transient(status: int) -> None:
    with pytest.raises(TransientError) as excinfo:
        _stt(Recorder(default=_reply(status))).transcribe(REQUEST)

    assert excinfo.value.error.code == f"http_{status}"


@pytest.mark.parametrize("status", [400, 404, 413, 422])
def test_groq_client_statuses_are_permanent(status: int) -> None:
    with pytest.raises(PermanentError) as excinfo:
        _stt(Recorder(default=_reply(status))).transcribe(REQUEST)

    assert excinfo.value.error.code == f"http_{status}"


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(_reply(204), id="no-content"),
        pytest.param(_reply(302, headers={"location": "https://example.invalid/"}), id="redirect"),
    ],
)
def test_groq_unexpected_non_error_status_is_a_bad_response(response: httpx.Response) -> None:
    recorder = Recorder(default=response)

    with pytest.raises(PermanentError) as excinfo:
        _stt(recorder).transcribe(REQUEST)

    assert excinfo.value.error.code == "stt_bad_response"
    assert len(recorder.requests) == 1  # a redirect is not followed


MAPPED_ERRORS: list[tuple[type[httpx.TransportError], str]] = [
    (httpx.ConnectTimeout, "connect_timeout"),
    (httpx.ConnectError, "connect_error"),
    (httpx.PoolTimeout, "pool_timeout"),
    (httpx.ReadTimeout, "read_timeout"),
    (httpx.WriteTimeout, "write_timeout"),
    (httpx.ReadError, "connection_lost"),
    (httpx.RemoteProtocolError, "connection_lost"),
]


@pytest.mark.parametrize(("error_type", "code"), MAPPED_ERRORS)
def test_groq_transport_errors_are_transient(
    error_type: type[httpx.TransportError], code: str
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error_type("synthetic", request=request)

    with pytest.raises(TransientError) as excinfo:
        _stt(Recorder(default=fail)).transcribe(REQUEST)

    assert excinfo.value.error.code == code


def test_groq_unmapped_httpx_error_propagates_unchanged() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError("synthetic")

    with pytest.raises(httpx.LocalProtocolError):
        _stt(Recorder(default=fail)).transcribe(REQUEST)


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(_reply(200, content=b"not json " + MARKER.encode()), id="not-json"),
        pytest.param(_reply(200, content=b"[]"), id="json-array"),
        pytest.param(_reply(200, json={"segments": []}), id="no-text"),
        pytest.param(
            _reply(200, json={"text": "x", "segments": [{"start": "a"}]}), id="bad-segment"
        ),
        pytest.param(
            _reply(200, json={"text": "x", "segments": [{"start": 2.0, "end": 1.0, "text": "y"}]}),
            id="end-before-start",
        ),
    ],
)
def test_groq_bad_response_is_permanent(response: httpx.Response) -> None:
    with pytest.raises(PermanentError) as excinfo:
        _stt(Recorder(default=response)).transcribe(REQUEST)

    error = excinfo.value
    assert (error.error.code, error.error.message) == (
        "stt_bad_response",
        "unexpected stt response",
    )
    assert error.__cause__ is None
    assert error.__suppress_context__
    assert MARKER not in repr(error)


def test_groq_missing_key_sends_nothing() -> None:
    recorder = Recorder()

    with pytest.raises(PermanentError) as excinfo:
        _stt(recorder, key=None).transcribe(REQUEST)

    assert (excinfo.value.error.code, excinfo.value.error.message) == (
        "auth",
        "stt api key not set",
    )
    assert recorder.requests == []


@contextmanager
def _captured(*names: str) -> Iterator[list[logging.LogRecord]]:
    records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Collect(level=logging.DEBUG)
    saved = [(logging.getLogger(name), logging.getLogger(name).level) for name in names]
    for logger, _ in saved:
        logger.setLevel(logging.DEBUG)
        logger.addHandler(handler)
    try:
        yield records
    finally:
        for logger, level in saved:
            logger.removeHandler(handler)
            logger.setLevel(level)


def test_groq_key_never_leaks() -> None:
    recorder = Recorder(default=_reply(401, json={"error": KEY}))
    stt = _stt(recorder)

    with _captured("demo", "httpx", "httpcore") as records:
        with pytest.raises(PermanentError) as excinfo:
            stt.transcribe(REQUEST)

    error = excinfo.value
    for text in (str(error), error.error.message, repr(error), repr(stt)):
        assert KEY not in text
        assert "gsk_" not in text
    dumped = "\n".join(f"{record.getMessage()} {record.__dict__!r}" for record in records)
    assert KEY not in dumped
    assert "gsk_" not in dumped


def test_groq_timeouts() -> None:
    recorder = Recorder()

    _stt(recorder).transcribe(REQUEST)

    assert recorder.requests[0].extensions["timeout"] == {
        "connect": 10.0,
        "read": 120.0,
        "write": 120.0,
        "pool": 10.0,
    }
    assert DEFAULT_TIMEOUT == httpx.Timeout(connect=10.0, read=120.0, write=120.0, pool=10.0)


def test_groq_close_is_safe_to_call() -> None:
    stt = _stt(Recorder())
    stt.transcribe(REQUEST)

    stt.close()
