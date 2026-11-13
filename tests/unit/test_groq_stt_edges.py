"""Task 3.2 (builder's additions): `GroqSTT` edges the acceptance tests leave out."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr

from tests.fakes.groq_http import KEY, Recorder, multipart_parts
from tests.fakes.wav import wav_bytes
from voxrelay.queue.errors import PermanentError, RateLimitedError, TransientError
from voxrelay.stt.groq import GroqSTT
from voxrelay.stt.model import SttRequest

REQUEST = SttRequest(UUID(int=9), wav_bytes(seconds=1.0), 1.0, "tr")
OTHER = SttRequest(UUID(int=10), wav_bytes(seconds=1.0), 1.0, "tr")
AHEAD_S = 90.0
SLACK_S = 10.0
THREE_REQUESTS = 3


def _stt(recorder: Recorder) -> GroqSTT:
    return GroqSTT(SecretStr(KEY), transport=recorder.transport())


def test_default_clock_is_the_real_utc_clock() -> None:
    ahead = datetime.now(UTC) + timedelta(seconds=AHEAD_S)
    reply = httpx.Response(429, headers={"retry-after": format_datetime(ahead, usegmt=True)})

    with pytest.raises(RateLimitedError) as excinfo:
        _stt(Recorder(default=reply)).transcribe(REQUEST)

    hint = excinfo.value.error.retry_after_s
    assert hint is not None
    assert AHEAD_S - SLACK_S <= hint <= AHEAD_S


@pytest.mark.parametrize("status", [199, 201, 202, 300, 600, 700])
def test_any_other_status_is_a_bad_response(status: int) -> None:
    with pytest.raises(PermanentError) as excinfo:
        _stt(Recorder(default=httpx.Response(status))).transcribe(REQUEST)

    assert excinfo.value.error.code == "stt_bad_response"


def test_non_finite_numbers_in_a_segment_are_a_bad_response() -> None:
    body = b'{"text": "x", "segments": [{"start": NaN, "end": 1.0, "text": "y"}]}'

    with pytest.raises(PermanentError) as excinfo:
        _stt(Recorder(default=httpx.Response(200, content=body))).transcribe(REQUEST)

    assert excinfo.value.error.code == "stt_bad_response"


def test_negative_segment_start_is_a_bad_response() -> None:
    body = {"text": "x", "segments": [{"start": -1.0, "end": 1.0, "text": "y"}]}

    with pytest.raises(PermanentError) as excinfo:
        _stt(Recorder(default=httpx.Response(200, json=body))).transcribe(REQUEST)

    assert excinfo.value.error.code == "stt_bad_response"


def test_missing_segments_key_is_an_empty_list() -> None:
    transcript = _stt(Recorder(default=httpx.Response(200, json={"text": " tamam "}))).transcribe(
        REQUEST
    )

    assert (transcript.text, transcript.segments) == ("tamam", ())


def test_every_request_is_its_own_upload() -> None:
    recorder = Recorder()
    stt = _stt(recorder)

    stt.transcribe(REQUEST)
    stt.transcribe(REQUEST)
    stt.transcribe(OTHER)

    assert len(recorder.requests) == THREE_REQUESTS  # identical audio is sent again, never cached
    assert all(multipart_parts(sent)["file"].value == REQUEST.audio for sent in recorder.requests)


def test_base_url_is_configurable_and_the_path_is_appended() -> None:
    recorder = Recorder()
    stt = GroqSTT(
        SecretStr(KEY), base_url="https://stt.example.invalid/v9/", transport=recorder.transport()
    )

    stt.transcribe(REQUEST)

    assert str(recorder.requests[0].url) == "https://stt.example.invalid/v9/audio/transcriptions"


def test_the_client_never_follows_redirects() -> None:
    recorder = Recorder(
        script=[httpx.Response(307, headers={"location": "https://other.invalid/steal"})]
    )

    with pytest.raises(PermanentError):
        _stt(recorder).transcribe(REQUEST)

    assert [str(sent.url) for sent in recorder.requests] == [
        "https://api.groq.com/openai/v1/audio/transcriptions"
    ]


@contextmanager
def _captured(*names: str) -> Iterator[list[logging.LogRecord]]:
    """Every record the named loggers emit at DEBUG while the block runs."""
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


# Keys httpx or h11 would refuse as a header value (or that no real key looks like). The needle is
# a distinctive part of the key that must not appear anywhere in what the failure carries.
BAD_KEYS = [
    pytest.param("gsk_x \r", "gsk_x", id="trailing-space-and-cr"),
    pytest.param("gsk_x ", "gsk_x", id="trailing-space"),
    pytest.param("gsk_x\n", "gsk_x", id="trailing-newline"),
    pytest.param("gsk_\u2019", "gsk_", id="non-ascii-quote"),
    pytest.param("gsk x", "gsk", id="inner-space"),
    pytest.param("a" * 513, "a" * 20, id="too-long"),
    pytest.param("", "gsk_", id="empty"),
    pytest.param(" ", "gsk_", id="blank"),
]


@pytest.mark.parametrize(("key", "needle"), BAD_KEYS)
def test_a_key_that_is_not_a_header_token_sends_nothing(key: str, needle: str) -> None:
    recorder = Recorder()
    stt = GroqSTT(SecretStr(key), transport=recorder.transport())

    with _captured("demo", "httpx", "httpcore") as records:
        with pytest.raises(PermanentError) as excinfo:
            stt.transcribe(REQUEST)

    error = excinfo.value
    assert (error.error.code, error.error.message) == ("auth", "stt api key invalid")
    assert recorder.requests == []
    for text in (str(error), repr(error), repr(error.args), error.error.message, repr(stt)):
        assert needle not in text
    assert error.__cause__ is None
    assert error.__context__ is None
    dumped = "\n".join(f"{record.getMessage()} {record.__dict__!r}" for record in records)
    assert needle not in dumped


def test_the_longest_accepted_key_is_sent() -> None:
    key = "".join(chr(33 + index % 94) for index in range(512))  # every printable ASCII symbol
    recorder = Recorder()

    GroqSTT(SecretStr(key), transport=recorder.transport()).transcribe(REQUEST)

    assert recorder.requests[0].headers["authorization"] == f"Bearer {key}"


UNMAPPED: list[type[httpx.RequestError]] = [
    httpx.LocalProtocolError,
    httpx.UnsupportedProtocol,
    httpx.DecodingError,
    httpx.TooManyRedirects,
]


@pytest.mark.parametrize("error_type", UNMAPPED)
def test_unmapped_httpx_errors_leave_without_the_request_or_the_key(
    error_type: type[httpx.RequestError],
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error_type(f"Illegal header value b'Bearer {KEY}'", request=request)

    with pytest.raises(error_type) as excinfo:
        _stt(Recorder(default=fail)).transcribe(REQUEST)

    error = excinfo.value
    assert KEY not in str(error)
    assert KEY not in repr(error)
    assert KEY not in repr(error.args)
    assert error.__cause__ is None
    assert error.__context__ is None
    with pytest.raises(RuntimeError):  # the request, and with it the headers, is not attached
        _ = error.request


MAPPED: list[type[httpx.TransportError]] = [
    httpx.ConnectTimeout,
    httpx.ConnectError,
    httpx.PoolTimeout,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.ReadError,
    httpx.RemoteProtocolError,
]


@pytest.mark.parametrize("error_type", MAPPED)
def test_mapped_transport_errors_carry_neither_cause_nor_context(
    error_type: type[httpx.TransportError],
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error_type("synthetic", request=request)

    with pytest.raises(TransientError) as excinfo:
        _stt(Recorder(default=fail)).transcribe(REQUEST)

    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None
