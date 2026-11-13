"""Task 4.2: helpers to fake Groq's chat-completions API with `httpx.MockTransport`.

Reuses `tests.fakes.groq_http.Recorder` (records requests, answers from a script). Every reply
here is synthetic: a JSON document with fictional names, or a deliberately broken one.
"""

import json
from typing import Any

import httpx

from tests.fakes.groq_http import KEY, Recorder, Reply

CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

__all__ = [
    "CHAT_URL",
    "EMPTY_EXTRACTION_JSON",
    "KEY",
    "chat_recorder",
    "chat_reply",
    "extract_recorder",
    "extraction_reply",
    "names_reply",
    "sent_body",
]


def chat_reply(content: object) -> httpx.Response:
    """A 200 chat completion whose single choice has `content` (any JSON value, even null)."""
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def names_reply(*names: str) -> httpx.Response:
    """A valid 200 answer: the content is the JSON document `{"names": [...]}`."""
    return chat_reply(json.dumps({"names": list(names)}))


def chat_recorder(*script: Reply, default: httpx.Response | None = None) -> Recorder:
    """A recorder answering `script` in order, then `default` (an empty valid names reply)."""
    return Recorder(script=list(script), default=default or names_reply())


def sent_body(request: httpx.Request) -> dict[str, Any]:
    """The JSON body the client sent."""
    body: dict[str, Any] = json.loads(request.content)
    return body


# Task 5.1: the extraction schema's empty answer, written out so this module imports no production
# code (the Task 4.2 suites import it too).
EMPTY_EXTRACTION_JSON = json.dumps(
    {
        "meeting": {
            "kind": "none",
            "day": {
                "type": "none",
                "weekday": None,
                "week_offset": None,
                "day": None,
                "month": None,
            },
            "time": None,
            "part_of_day": None,
            "qualifier": None,
            "raw_phrase": None,
        },
        "complaint": {"present": False, "summary": None},
    }
)


def extraction_reply(content: str) -> httpx.Response:
    """A valid-looking 200 answer whose content is `content` (a `CallExtraction` JSON document)."""
    return chat_reply(content)


def extract_recorder(*script: Reply, default: httpx.Response | None = None) -> Recorder:
    """A recorder answering `script` in order, then `default` (the empty extraction)."""
    return Recorder(script=list(script), default=default or extraction_reply(EMPTY_EXTRACTION_JSON))
