"""Task 3.2: helpers to fake Groq's HTTP API with `httpx.MockTransport` (no network, no real key).

`multipart_parts` reads back what the client uploaded; `Recorder` is a handler that records every
request and answers from a script (or a callable), so a test can say "401, then 429, then 200".
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

KEY = "gsk_test_not_a_real_key"
TRANSCRIPTIONS_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


@dataclass(frozen=True)
class Part:
    """One multipart form field as received."""

    name: str
    value: bytes
    filename: str | None
    content_type: str | None


def multipart_parts(request: httpx.Request) -> dict[str, Part]:
    """The multipart body of `request` by field name (fields are unique in this API)."""
    content_type = request.headers["content-type"]
    assert content_type.startswith("multipart/form-data"), content_type
    boundary = content_type.split("boundary=", 1)[1].encode("ascii")
    parts: dict[str, Part] = {}
    for raw in request.content.split(b"--" + boundary)[1:-1]:
        head, _, payload = raw.partition(b"\r\n\r\n")
        payload = payload.removesuffix(b"\r\n")
        header_text = head.decode("utf-8", errors="replace")
        name = re.search(r'name="([^"]*)"', header_text)
        filename = re.search(r'filename="([^"]*)"', header_text)
        part_type = re.search(r"(?im)^content-type:\s*(\S+)", header_text)
        assert name is not None, "multipart part without a name"
        parts[name.group(1)] = Part(
            name.group(1),
            payload,
            filename.group(1) if filename else None,
            part_type.group(1) if part_type else None,
        )
    return parts


def verbose_json(text: str, *, duration: float = 3.0) -> httpx.Response:
    """A 200 `verbose_json` answer with one segment holding `text`."""
    body: dict[str, Any] = {
        "text": text,
        "language": "turkish",
        "duration": duration,
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": duration,
                "text": text,
                "no_speech_prob": 0.01,
                "avg_logprob": -0.2,
                "tokens": [1],
            }
        ],
    }
    return httpx.Response(200, json=body)


type Reply = httpx.Response | Exception


@dataclass
class Recorder:
    """A MockTransport handler: records requests, replies from `script` then `default`.

    `script` items are responses or exceptions (raised); `default` is a response or a callable
    producing one. Thread-safe enough for the single-threaded `run_once` tests.
    """

    script: list[Reply] = field(default_factory=list)
    default: httpx.Response | Callable[[httpx.Request], httpx.Response] = field(
        default_factory=lambda: verbose_json("synthetic")
    )
    requests: list[httpx.Request] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.script:
            reply = self.script.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        return self.default(request) if callable(self.default) else self.default

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)
