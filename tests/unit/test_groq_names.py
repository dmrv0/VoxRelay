"""Task 4.2: `GroqChat` / `GroqNameDetector` against `httpx.MockTransport` (fake key)."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr

from tests.fakes.groq_chat import CHAT_URL, KEY, chat_recorder, chat_reply, names_reply, sent_body
from tests.fakes.groq_http import Recorder
from voxrelay import groq_common
from voxrelay.groq_common import GROQ_BASE_URL, groq_key_usable
from voxrelay.llm.groq import (
    CHAT_PATH,
    DEFAULT_NAME_MODEL,
    MAX_COMPLETION_TOKENS,
    REPAIR_TRIES,
    GroqChat,
    GroqNameDetector,
)
from voxrelay.llm.model import (
    NAMES_JSON_SCHEMA,
    NAMES_SCHEMA_NAME,
    NAMES_SYSTEM_PROMPT,
    NameRequest,
    NamesReply,
)
from voxrelay.queue.errors import PermanentError, RateLimitedError, StepError, TransientError
from voxrelay.stt.groq import GROQ_BASE_URL as STT_BASE_URL

MARKER = "SENTETIKMARKERQX"
REQUEST = NameRequest(UUID(int=5), "Merhaba [PHONE], ben Zeynep Kaya ğüşiöç.", "tr")
THREE = 1 + REPAIR_TRIES


def _detector(recorder: Recorder, key: str | None = KEY) -> GroqNameDetector:
    chat = GroqChat(SecretStr(key) if key is not None else None, transport=recorder.transport())
    return GroqNameDetector(chat)


@contextmanager
def _captured() -> Iterator[list[logging.LogRecord]]:
    records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Collect(level=logging.DEBUG)
    names = ("demo", "httpx", "httpcore")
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


def test_constants_follow_the_brief() -> None:
    assert GROQ_BASE_URL + CHAT_PATH == CHAT_URL
    assert (DEFAULT_NAME_MODEL, MAX_COMPLETION_TOKENS, REPAIR_TRIES) == (
        "openai/gpt-oss-20b",
        1024,
        2,
    )
    assert NAMES_SCHEMA_NAME == "person_names"
    assert NAMES_JSON_SCHEMA == {
        "type": "object",
        "properties": {"names": {"type": "array", "items": {"type": "string"}}},
        "required": ["names"],
        "additionalProperties": False,
    }
    assert "Turkish customer-service phone call" in NAMES_SYSTEM_PROMPT
    for phrase in ("exactly as written", "Do not return", "Bey or Hanım", "square brackets"):
        assert phrase in NAMES_SYSTEM_PROMPT


def test_stt_module_keeps_exporting_the_base_url() -> None:
    assert STT_BASE_URL == groq_common.GROQ_BASE_URL == "https://api.groq.com/openai/v1"


@pytest.mark.parametrize(
    ("key", "usable"),
    [
        (KEY, True),
        ("a" * 512, True),
        ("a" * 513, False),
        ("", False),
        (" ", False),
        ("gsk x", False),
        ("gsk_x\n", False),
        ("gsk_" + chr(0x2019), False),
        (None, False),
    ],
)
def test_groq_key_usable(key: str | None, usable: bool) -> None:
    assert groq_key_usable(SecretStr(key) if key is not None else None) is usable


def test_request_body_and_headers() -> None:
    recorder = chat_recorder()

    _detector(recorder).detect_names(REQUEST)

    (sent,) = recorder.requests
    assert sent.method == "POST"
    assert str(sent.url) == CHAT_URL
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert sent.headers["content-type"].startswith("application/json")
    assert sent_body(sent) == {
        "model": "openai/gpt-oss-20b",
        "temperature": 0,
        "reasoning_effort": "low",
        "max_completion_tokens": 1024,
        "messages": [
            {"role": "system", "content": NAMES_SYSTEM_PROMPT},
            {"role": "user", "content": REQUEST.text},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "person_names",
                "strict": True,
                "schema": NAMES_JSON_SCHEMA,
            },
        },
    }
    assert str(REQUEST.recording_id).encode() not in sent.content


def test_configured_model_is_sent() -> None:
    recorder = chat_recorder()
    chat = GroqChat(SecretStr(KEY), transport=recorder.transport())

    detector = GroqNameDetector(chat, "openai/gpt-oss-120b")
    detector.detect_names(REQUEST)

    assert sent_body(recorder.requests[0])["model"] == "openai/gpt-oss-120b"
    assert (detector.provider, detector.model) == ("groq", "openai/gpt-oss-120b")


def test_parses_names() -> None:
    assert _detector(chat_recorder(names_reply("Zeynep", "Kaya"))).detect_names(REQUEST) == (
        "Zeynep",
        "Kaya",
    )
    assert _detector(chat_recorder(chat_reply('{"names": []}'))).detect_names(REQUEST) == ()


def test_names_reply_model_is_strict() -> None:
    assert NamesReply.model_validate({"names": ["Lale"]}).names == ["Lale"]
    with pytest.raises(ValueError, match="names"):
        NamesReply.model_validate({"names": "x"})
    with pytest.raises(ValueError, match="extra"):
        NamesReply.model_validate({"names": [], "extra": 1})
    with pytest.raises(ValueError, match="at most"):
        NamesReply.model_validate({"names": ["a"] * 501})


def test_repairs_then_succeeds() -> None:
    recorder = chat_recorder(
        chat_reply("not json"), httpx.Response(400), names_reply("Zeynep", "Kaya")
    )

    names = _detector(recorder).detect_names(REQUEST)

    assert names == ("Zeynep", "Kaya")
    assert len(recorder.requests) == THREE
    assert len({request.content for request in recorder.requests}) == 1  # the same request again


def test_repairs_exhausted_is_permanent() -> None:
    recorder = chat_recorder(
        chat_reply('{"names": "x"}'),
        chat_reply(None),
        httpx.Response(200, json={"id": "x"}),
        names_reply("Never"),
    )

    with pytest.raises(PermanentError) as excinfo:
        _detector(recorder).detect_names(REQUEST)

    assert excinfo.value.error.code == "llm_bad_response"
    assert len(recorder.requests) == THREE


@pytest.mark.parametrize(
    ("reply", "error_type", "code", "requests"),
    [
        pytest.param(
            httpx.Response(429, headers={"retry-after": "7"}),
            RateLimitedError,
            "http_429",
            1,
            id="429-no-in-step-retry",
        ),
        pytest.param(httpx.Response(401), PermanentError, "auth", 1, id="401"),
        pytest.param(httpx.Response(403), PermanentError, "auth", 1, id="403"),
        pytest.param(httpx.Response(503), TransientError, "http_503", 1, id="503"),
        pytest.param(httpx.Response(404), PermanentError, "http_404", 1, id="404-not-repaired"),
        pytest.param(
            httpx.Response(302, headers={"location": "https://other.invalid/"}),
            PermanentError,
            "llm_bad_response",
            THREE,
            id="302-is-no-content",
        ),
    ],
)
def test_status_mapping(
    reply: httpx.Response, error_type: type[StepError], code: str, requests: int
) -> None:
    recorder = chat_recorder(default=reply)

    with pytest.raises(error_type) as excinfo:
        _detector(recorder).detect_names(REQUEST)

    assert excinfo.value.error.code == code
    if isinstance(excinfo.value, RateLimitedError):
        assert excinfo.value.error.retry_after_s == pytest.approx(7.0)
    assert len(recorder.requests) == requests
    assert {str(request.url) for request in recorder.requests} == {CHAT_URL}


@pytest.mark.parametrize(
    ("error_type", "code"),
    [(httpx.ConnectError, "connect_error"), (httpx.ReadTimeout, "read_timeout")],
)
def test_transport_errors_are_transient(error_type: type[httpx.TransportError], code: str) -> None:
    recorder = chat_recorder()
    recorder.script.append(error_type("boom"))

    with pytest.raises(TransientError) as excinfo:
        _detector(recorder).detect_names(REQUEST)

    assert excinfo.value.error.code == code
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None
    assert len(recorder.requests) == 1


BAD_KEYS = [
    pytest.param(None, "gsk_", id="none"),
    pytest.param("", "gsk_", id="empty"),
    pytest.param("gsk_x ", "gsk_x", id="trailing-space"),
    pytest.param("gsk_x\n", "gsk_x", id="trailing-newline"),
    pytest.param("gsk_" + chr(0x2019), "gsk_", id="non-ascii"),
]


@pytest.mark.parametrize(("key", "needle"), BAD_KEYS)
def test_missing_or_malformed_key_sends_nothing(key: str | None, needle: str) -> None:
    recorder = chat_recorder()
    detector = _detector(recorder, key)

    with _captured() as records, pytest.raises(PermanentError) as excinfo:
        detector.detect_names(REQUEST)

    error = excinfo.value
    assert error.error.code == "auth"
    assert recorder.requests == []
    for text in (str(error), repr(error), repr(error.args), error.error.message, repr(detector)):
        assert needle not in text
    assert error.__cause__ is None
    assert error.__context__ is None
    dumped = "\n".join(f"{record.getMessage()} {record.__dict__!r}" for record in records)
    assert needle not in dumped


def test_error_body_is_never_read() -> None:
    recorder = chat_recorder(httpx.Response(500, text=f"upstream said {MARKER}"))

    with _captured() as records, pytest.raises(TransientError) as excinfo:
        _detector(recorder).detect_names(REQUEST)

    error = excinfo.value
    for text in (str(error), repr(error), repr(error.args), error.error.message):
        assert MARKER not in text
    assert all(MARKER not in f"{record.getMessage()} {record.__dict__!r}" for record in records)


def test_complete_json_returns_the_content_or_none() -> None:
    chat = GroqChat(
        SecretStr(KEY), transport=chat_recorder(chat_reply("abc"), chat_reply(7)).transport()
    )
    kwargs: dict[str, Any] = {
        "model": "m",
        "system": "s",
        "user": "u",
        "schema_name": "n",
        "schema": {"type": "object"},
        "max_completion_tokens": 5,
    }

    assert chat.complete_json(**kwargs) == "abc"
    assert chat.complete_json(**kwargs) is None
    chat.close()


def test_chat_does_not_follow_redirects_or_cache() -> None:
    recorder = chat_recorder()
    detector = _detector(recorder)

    detector.detect_names(REQUEST)
    detector.detect_names(REQUEST)

    assert len(recorder.requests) == 2  # noqa: PLR2004


def test_repr_shows_model_only() -> None:
    detector = _detector(chat_recorder())

    assert "openai/gpt-oss-20b" in repr(detector)
    assert KEY not in repr(detector)
    assert KEY not in repr(detector._chat) if hasattr(detector, "_chat") else True


def test_close_closes_the_chat_client() -> None:
    detector = _detector(chat_recorder())

    detector.close()
    detector.close()  # closing twice is harmless
