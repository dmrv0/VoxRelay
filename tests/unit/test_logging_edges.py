"""Task 1.1 (builder): edge cases of voxrelay.logging beyond the acceptance tests."""

import io
import json
import logging
import math

import pytest

from voxrelay.logging import JsonFormatter, configure_logging, get_logger

LOGGER_NAME = "voxrelay.edges"
INVALID_EVENT = "log.invalid_event"


def _format(**attributes: object) -> dict[str, object]:
    record = logging.makeLogRecord(
        {"name": LOGGER_NAME, "levelno": logging.INFO, "levelname": "INFO", **attributes}
    )
    parsed = json.loads(JsonFormatter().format(record))
    assert isinstance(parsed, dict)
    return parsed


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_dropped_to_keep_the_line_valid_json(value: float) -> None:
    parsed = _format(msg="step.timed", duration_ms=value, tenant_id="demo")

    assert "duration_ms" not in parsed
    assert parsed["tenant_id"] == "demo"


def _raw(**attributes: object) -> str:
    return JsonFormatter().format(
        logging.makeLogRecord({"name": LOGGER_NAME, "levelname": "INFO", **attributes})
    )


def test_non_string_event_is_replaced_by_a_constant() -> None:
    parsed = _format(msg=42)

    assert parsed["event"] == INVALID_EVENT
    # `ts` is dropped first: a timestamp can contain "42" by chance.
    without_ts = {key: value for key, value in json.loads(_raw(msg=42)).items() if key != "ts"}
    assert "42" not in json.dumps(without_ts)


def test_exception_object_as_event_does_not_leak_its_text() -> None:
    line = _raw(msg=ValueError("TCKN 10000000146"))

    assert json.loads(line)["event"] == INVALID_EVENT
    assert "10000000146" not in line


def test_free_text_event_does_not_leak_its_text() -> None:
    phone = "05321234567"
    line = _raw(msg=f"caller {phone} asked for a callback")

    assert json.loads(line)["event"] == INVALID_EVENT
    assert phone not in line


@pytest.mark.parametrize("event", ["ingest.completed", "a", "step_2.done", "a.b.c_d.e9"])
def test_constant_dotted_events_are_kept(event: str) -> None:
    assert _format(msg=event)["event"] == event


@pytest.mark.parametrize(
    "event",
    ["", "Ingest.completed", "a..b", ".a", "a.", "call.%s", "has space", "x.y\n", "ayşe.y"],
)
def test_events_that_are_not_constant_dotted_names_are_replaced(event: str) -> None:
    assert _format(msg=event)["event"] == INVALID_EVENT


def test_exc_info_without_exception_type_adds_nothing() -> None:
    parsed = _format(msg="step.failed", exc_info=(None, None, None))

    assert "exc_type" not in parsed


def test_non_ascii_values_are_escaped() -> None:
    parsed_line = JsonFormatter().format(
        logging.makeLogRecord({"msg": "x.y", "levelname": "INFO", "tenant_id": "şirket"})
    )

    assert parsed_line.isascii()
    assert json.loads(parsed_line)["tenant_id"] == "şirket"


def test_default_stream_is_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO")

    get_logger(LOGGER_NAME).info("ingest.completed")

    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["event"] == "ingest.completed"


def test_reconfiguring_replaces_the_previous_stream() -> None:
    first, second = io.StringIO(), io.StringIO()

    configure_logging("INFO", stream=first)
    configure_logging("INFO", stream=second)
    get_logger(LOGGER_NAME).info("ingest.completed")

    assert first.getvalue() == ""
    assert len(second.getvalue().splitlines()) == 1
