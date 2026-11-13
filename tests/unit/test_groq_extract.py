"""Task 5.1: `GroqIntentExtractor` / `complete_validated` against `httpx.MockTransport`."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr

from tests.extract_data import MARKER, MASKED, REPLY, meeting_dict, reply_dict
from tests.fakes.groq_chat import (
    CHAT_URL,
    EMPTY_EXTRACTION_JSON,
    KEY,
    chat_reply,
    extract_recorder,
    extraction_reply,
    sent_body,
)
from tests.fakes.groq_http import Recorder
from voxrelay.llm.extract_model import (
    EXTRACTION_JSON_SCHEMA,
    EXTRACTION_SCHEMA_NAME,
    EXTRACTION_SYSTEM_PROMPT,
    CallExtraction,
    ExtractRequest,
)
from voxrelay.llm.groq import (
    DEFAULT_EXTRACT_MODEL,
    EXTRACT_MAX_COMPLETION_TOKENS,
    REPAIR_TRIES,
    GroqChat,
    GroqIntentExtractor,
)
from voxrelay.queue.errors import PermanentError, RateLimitedError, StepError, TransientError

REQUEST = ExtractRequest(UUID(int=5), MASKED, "tr")
THREE = 1 + REPAIR_TRIES
# A well-formed document that breaks a cross-field rule: kind none with a time.
KIND_NONE_WITH_TIME = chat_reply(
    json.dumps({**reply_dict(), "meeting": meeting_dict(time="10:00")})
)


def _extractor(recorder: Recorder, key: str | None = KEY) -> GroqIntentExtractor:
    chat = GroqChat(SecretStr(key) if key is not None else None, transport=recorder.transport())
    return GroqIntentExtractor(chat)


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


def test_request_body() -> None:
    recorder = extract_recorder(extraction_reply(REPLY.model_dump_json()))

    _extractor(recorder).extract(REQUEST)

    (sent,) = recorder.requests
    assert (DEFAULT_EXTRACT_MODEL, EXTRACT_MAX_COMPLETION_TOKENS) == ("openai/gpt-oss-120b", 2048)
    assert (sent.method, str(sent.url)) == ("POST", CHAT_URL)
    assert sent.headers["authorization"] == f"Bearer {KEY}"
    assert sent_body(sent) == {
        "model": "openai/gpt-oss-120b",
        "temperature": 0,
        "reasoning_effort": "low",
        "max_completion_tokens": 2048,
        "messages": [
            {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": MASKED},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": EXTRACTION_SCHEMA_NAME,
                "strict": True,
                "schema": EXTRACTION_JSON_SCHEMA,
            },
        },
    }
    assert EXTRACTION_SCHEMA_NAME == "call_extraction"
    assert str(REQUEST.recording_id).encode() not in sent.content


def test_parses_reply() -> None:
    recorder = extract_recorder(extraction_reply(REPLY.model_dump_json()))

    assert _extractor(recorder).extract(REQUEST) == REPLY
    assert _extractor(extract_recorder()).extract(REQUEST) == CallExtraction.empty()
    assert CallExtraction.model_validate_json(EMPTY_EXTRACTION_JSON) == CallExtraction.empty()


def test_repairs_then_succeeds() -> None:
    recorder = extract_recorder(
        KIND_NONE_WITH_TIME, httpx.Response(400), extraction_reply(REPLY.model_dump_json())
    )

    assert _extractor(recorder).extract(REQUEST) == REPLY
    assert len(recorder.requests) == THREE
    assert len({request.content for request in recorder.requests}) == 1  # the same request again


def test_repairs_exhausted_is_permanent() -> None:
    recorder = extract_recorder(
        KIND_NONE_WITH_TIME,
        chat_reply("not json"),
        httpx.Response(200, json={"id": "x"}),
        extraction_reply(REPLY.model_dump_json()),
    )

    with pytest.raises(PermanentError) as excinfo:
        _extractor(recorder).extract(REQUEST)

    assert excinfo.value.error.code == "llm_bad_response"
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None
    assert len(recorder.requests) == THREE


@pytest.mark.parametrize(
    ("reply", "error_type", "code", "requests"),
    [
        pytest.param(
            httpx.Response(429, headers={"retry-after": "7"}),
            RateLimitedError,
            "http_429",
            1,
            id="429",
        ),
        pytest.param(httpx.Response(401), PermanentError, "auth", 1, id="401"),
        pytest.param(httpx.Response(403), PermanentError, "auth", 1, id="403"),
        pytest.param(httpx.Response(503), TransientError, "http_503", 1, id="503"),
        pytest.param(httpx.Response(404), PermanentError, "http_404", 1, id="404-not-repaired"),
    ],
)
def test_status_mapping(
    reply: httpx.Response, error_type: type[StepError], code: str, requests: int
) -> None:
    recorder = extract_recorder(default=reply)

    with pytest.raises(error_type) as excinfo:
        _extractor(recorder).extract(REQUEST)

    assert excinfo.value.error.code == code
    if isinstance(excinfo.value, RateLimitedError):
        assert excinfo.value.error.retry_after_s == pytest.approx(7.0)
    assert len(recorder.requests) == requests


@pytest.mark.parametrize("key", [None, "", "gsk_x\n"])
def test_missing_key_sends_nothing(key: str | None) -> None:
    recorder = extract_recorder()

    with pytest.raises(PermanentError) as excinfo:
        _extractor(recorder, key).extract(REQUEST)

    assert excinfo.value.error.code == "auth"
    assert recorder.requests == []


def test_error_body_is_never_read() -> None:
    recorder = extract_recorder(httpx.Response(500, text=f"upstream said {MARKER}"))

    with _captured() as records, pytest.raises(TransientError) as excinfo:
        _extractor(recorder).extract(REQUEST)

    error = excinfo.value
    for text in (str(error), repr(error), repr(error.args), error.error.message):
        assert MARKER not in text
    assert all(MARKER not in f"{record.getMessage()} {record.__dict__!r}" for record in records)


def test_repr_shows_model_only() -> None:
    extractor = _extractor(extract_recorder())

    assert "openai/gpt-oss-120b" in repr(extractor)
    assert "groq" in repr(extractor)
    assert (extractor.provider, extractor.model) == ("groq", "openai/gpt-oss-120b")
    assert KEY not in repr(extractor)
    extractor.close()
    extractor.close()  # closing twice is harmless
