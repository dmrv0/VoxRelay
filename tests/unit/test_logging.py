"""Task 1.1: structured JSON logging with an allow-list (voxrelay.logging)."""

import io
import json
import logging
import logging.config
from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Any

import pytest
import uvicorn.config

from voxrelay.logging import ALLOWED_KEYS, JsonFormatter, configure_logging, get_logger

LOGGER_NAME = "voxrelay.test"
ATTEMPT = 3
UVICORN_LOGGERS = ("uvicorn", "uvicorn.error", "uvicorn.access")
DURATION_MS = 12.5
EXPECTED_ALLOWED_KEYS = frozenset(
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
        "route",  # Task 7.1: the matched route template, never the raw path
        "status_code",
    }
)


@pytest.fixture
def stream() -> io.StringIO:
    buffer = io.StringIO()
    configure_logging("INFO", stream=buffer)
    return buffer


def _lines(stream: io.StringIO) -> list[str]:
    return stream.getvalue().splitlines()


def _only_record(stream: io.StringIO) -> dict[str, Any]:
    lines = _lines(stream)
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert isinstance(parsed, dict)
    return parsed


def test_log_line_is_single_json_object(stream: io.StringIO) -> None:
    get_logger(LOGGER_NAME).info("ingest.completed")

    record = _only_record(stream)

    assert {"ts", "level", "logger", "event"} <= record.keys()
    assert record["event"] == "ingest.completed"
    assert record["level"] == "INFO"
    assert record["logger"] == LOGGER_NAME
    assert record["ts"].endswith("+00:00")
    assert datetime.fromisoformat(record["ts"]).utcoffset() == timedelta(0)


def test_allowed_keys_are_the_settled_set() -> None:
    assert frozenset(ALLOWED_KEYS) == EXPECTED_ALLOWED_KEYS


def test_logs_contain_no_transcript_text(stream: io.StringIO) -> None:
    get_logger(LOGGER_NAME).info(
        "step.started",
        extra={
            "tenant_id": "acme",
            "recording_id": "r1",
            "transcript": "Ben Ayşe Y\u0131lmaz, numaram 0532 123 45 67",
            "api_key": "vxr_abc",
        },
    )

    record = _only_record(stream)

    assert record["tenant_id"] == "acme"
    assert record["recording_id"] == "r1"
    assert "transcript" not in record
    assert "api_key" not in record
    raw = stream.getvalue()
    for leaked in ("Ayşe", "0532", "vxr_abc"):
        assert leaked not in raw


def test_scalar_extras_keep_their_json_types(stream: io.StringIO) -> None:
    get_logger(LOGGER_NAME).info(
        "ingest.completed",
        extra={
            "attempt": ATTEMPT,
            "duration_ms": DURATION_MS,
            "inserted": True,
            "error_code": None,
        },
    )

    record = _only_record(stream)

    assert record["attempt"] == ATTEMPT
    assert record["duration_ms"] == DURATION_MS
    assert record["inserted"] is True
    assert record["error_code"] is None


def test_log_args_never_interpolated(stream: io.StringIO) -> None:
    get_logger(LOGGER_NAME).info("call.%s", "05321234567")

    _only_record(stream)

    assert "05321234567" not in stream.getvalue()


def test_exception_logged_as_type_only(stream: io.StringIO) -> None:
    try:
        raise ValueError("TCKN 10000000146")
    except ValueError:
        get_logger(LOGGER_NAME).error("step.failed", exc_info=True)

    record = _only_record(stream)

    assert record["exc_type"] == "ValueError"
    raw = stream.getvalue()
    assert "10000000146" not in raw
    assert "Traceback" not in raw


def test_non_scalar_extra_values_dropped(stream: io.StringIO) -> None:
    get_logger(LOGGER_NAME).info(
        "step.started",
        extra={"step": {"x": "y"}, "attempt": [1, 2], "tenant_id": "acme"},
    )

    record = _only_record(stream)

    assert "step" not in record
    assert "attempt" not in record
    assert record["tenant_id"] == "acme"


def test_configure_logging_idempotent() -> None:
    root = logging.getLogger()
    root.handlers.clear()  # pytest's capture handlers are re-installed per phase by pytest itself
    buffer = io.StringIO()

    configure_logging("INFO", stream=buffer)
    configure_logging("INFO", stream=buffer)

    assert len(root.handlers) == 1
    get_logger(LOGGER_NAME).info("ingest.completed")
    assert len(_lines(buffer)) == 1


def test_configure_logging_respects_level() -> None:
    buffer = io.StringIO()
    configure_logging("WARNING", stream=buffer)
    log = get_logger(LOGGER_NAME)

    log.info("ingest.completed")
    log.warning("ingest.audio_missing")

    events = [json.loads(line)["event"] for line in _lines(buffer)]
    assert events == ["ingest.audio_missing"]


def test_json_formatter_formats_a_bare_record() -> None:
    record = logging.makeLogRecord(
        {
            "name": LOGGER_NAME,
            "levelno": logging.INFO,
            "levelname": "INFO",
            "msg": "x.y",
            "tenant_id": "demo",
            "secret": "do-not-print",
        }
    )

    line = JsonFormatter().format(record)

    parsed = json.loads(line)
    assert parsed["event"] == "x.y"
    assert parsed["tenant_id"] == "demo"
    assert "secret" not in parsed
    assert "do-not-print" not in line


@pytest.fixture
def restore_uvicorn_loggers() -> Iterator[None]:
    saved = [
        (log, list(log.handlers), log.propagate, log.level)
        for log in (logging.getLogger(name) for name in UVICORN_LOGGERS)
    ]
    yield
    for log, handlers, propagate, level in saved:
        log.handlers[:] = handlers
        log.propagate = propagate
        log.setLevel(level)


def test_uvicorn_loggers_emit_only_json_without_the_traceback(
    capsys: pytest.CaptureFixture[str], restore_uvicorn_loggers: None
) -> None:
    sentinel = "transcript-sentinelqx"
    logging.config.dictConfig(uvicorn.config.LOGGING_CONFIG)
    configure_logging("INFO")

    logging.getLogger("uvicorn.access").info('127.0.0.1 - "GET /recordings/secret HTTP/1.1" 200')
    try:
        raise ValueError(f"input_value={sentinel}")
    except ValueError:
        for name in UVICORN_LOGGERS:
            logging.getLogger(name).exception("Exception in ASGI application")

    captured = capsys.readouterr()
    lines = (captured.out + captured.err).splitlines()
    parsed = [json.loads(line) for line in lines]
    assert {record["logger"] for record in parsed} == set(UVICORN_LOGGERS)
    assert len(parsed) == len(UVICORN_LOGGERS)
    assert {record["exc_type"] for record in parsed} == {"ValueError"}
    assert sentinel not in captured.out + captured.err
