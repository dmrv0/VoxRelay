"""Structured JSON logging with an allow-list.

One JSON object per line. The formatter is deliberately blind: it never interpolates
`record.args`, never prints exception messages or tracebacks, and only copies `extra` fields whose
key is in `ALLOWED_KEYS` and whose value is a JSON scalar. Transcript text, names, numbers and
API keys therefore cannot reach a log line by accident. Events are constant dotted names such as
`ingest.completed`; variable data goes into allow-listed `extra` fields. Anything else used as
the message (free text, an f-string, an exception object) is replaced by `log.invalid_event`.

The HTTP client and the local speech model write free-text INFO lines (a request line with its URL,
"Processing audio with duration ..."): `configure_logging` raises those libraries to WARNING, so
they cannot fill the log with `log.invalid_event` lines or carry a locator into it. The API server
(uvicorn) is quieted the same way and loses its own plain-text handlers (their tracebacks would
reach stderr outside the formatter; now they come out as JSON with an `exc_type`). It runs with its
access log off: the API logs one `api.request` event of its own per request instead (route template
and status code, never the raw path).
"""

import json
import logging
import math
import re
import sys
from datetime import UTC, datetime
from typing import TextIO

ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "tenant_id",
        "recording_id",
        "job_id",
        "step",
        "attempt",
        "error_class",
        "error_code",
        "duration_ms",
        "external_id",
        "version",
        "inserted",
        "existing",
        "worker_id",
        "route",  # the matched route template of an API request, never the raw path
        "status_code",
    }
)

_HANDLER_NAME = "voxrelay-json"
# Third-party loggers whose INFO and DEBUG lines are free text: kept at WARNING.
_QUIET_LOGGERS = (
    "httpx",
    "httpcore",
    "httpx2",  # the HTTP stack of huggingface-hub 2.x (the local provider's model download)
    "httpcore2",
    "huggingface_hub",
    "faster_whisper",
    "uvicorn",  # startup/shutdown lines; the access log is off (`--no-access-log`)
    "uvicorn.error",
    "uvicorn.access",  # request lines carry the raw path; propagation must not revive them
)
# uvicorn installs plain-text handlers (propagate off) that print full tracebacks, whose pydantic
# `input_value=...` lines can hold transcript text: they are replaced by the JSON root handler.
_UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")
_EVENT_NAME = re.compile(r"[a-z0-9_]+(\.[a-z0-9_]+)*")
INVALID_EVENT = "log.invalid_event"


def _is_loggable(value: object) -> bool:
    """True for JSON scalars (bool is an int); non-finite floats are not valid JSON."""
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, str | int)


def _event_name(message: object) -> str:
    """The event if it is a constant dotted name, else a fixed marker (free text may hold PII)."""
    if isinstance(message, str) and _EVENT_NAME.fullmatch(message):
        return message
    return INVALID_EVENT


class JsonFormatter(logging.Formatter):
    """Render a log record as a single-line JSON object with allow-listed fields only."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": _event_name(record.msg),
        }
        fields = vars(record)
        for key in sorted(ALLOWED_KEYS.intersection(fields)):
            if _is_loggable(fields[key]):
                payload[key] = fields[key]
        exc_type = record.exc_info[0] if record.exc_info else None
        if exc_type is not None:
            payload["exc_type"] = exc_type.__name__
        return json.dumps(payload, ensure_ascii=True)


def configure_logging(level: str = "INFO", stream: TextIO | None = None) -> None:
    """Install one JSON handler on the root logger (stderr by default). Safe to call repeatedly."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if handler.get_name() == _HANDLER_NAME:
            root.removeHandler(handler)
            handler.close()
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(level.upper())
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in _UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True


def get_logger(name: str) -> logging.Logger:
    """Return the named logger (use `__name__`)."""
    return logging.getLogger(name)
