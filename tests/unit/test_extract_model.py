"""Task 5.1: the pure extraction model (`MeetingIntent`, `CallExtraction`, schema, request)."""

import ast
from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError

from tests.extract_data import (
    MARKER,
    REPLY,
    complaint_dict,
    day_dict,
    meeting_dict,
    reply_dict,
    tuesday_meeting_dict,
)
from tests.support import REPO_ROOT
from voxrelay.llm.extract_model import (
    EXTRACTION_JSON_SCHEMA,
    EXTRACTION_SCHEMA_NAME,
    EXTRACTOR_VERSION,
    CallExtraction,
    DayType,
    ExtractRequest,
    Weekday,
    extraction_prompt,
)

WEEKDAY = day_dict(type=DayType.WEEKDAY.value, weekday=Weekday.FRIDAY.value)
DATE = day_dict(type=DayType.DATE.value, day=5, month=11)


def _doc(
    meeting: dict[str, Any] | None = None, complaint: dict[str, Any] | None = None
) -> dict[str, Any]:
    """A document: the empty meeting and no complaint unless given."""
    return {
        "meeting": meeting if meeting is not None else meeting_dict(),
        "complaint": complaint if complaint is not None else complaint_dict(None),
    }


def _exact(**overrides: Any) -> dict[str, Any]:
    return {**tuesday_meeting_dict(), **overrides}


def _extra(path: tuple[str, ...]) -> dict[str, Any]:
    """The standard reply with one unexpected key at `path` (a parent chain of dict keys)."""
    document = reply_dict()
    node = document
    for key in path:
        node = node[key]
    node["unexpected"] = 1
    return document


VALID_VARIANTS = [
    pytest.param(reply_dict(), id="standard"),
    pytest.param(_doc(), id="empty"),
    pytest.param(
        _doc(meeting_dict(kind="window", day=WEEKDAY, part_of_day="afternoon")),
        id="window-weekday",
    ),
    pytest.param(
        _doc(
            meeting_dict(
                kind="exact",
                day={**WEEKDAY, "week_offset": 8},
                time="23:59",
                qualifier="after",
                raw_phrase="x" * 200,
            ),
            complaint_dict(),
        ),
        id="week-offset-8-time-2359-phrase-200",
    ),
    pytest.param(
        _doc(meeting_dict(kind="exact", day={**DATE, "month": None}, time="00:00")),
        id="date-without-month",
    ),
    pytest.param(
        _doc(meeting_dict(kind="asap", day=day_dict(type=DayType.TODAY.value))),
        id="asap-today",
    ),
    pytest.param(_doc(_exact(day={**WEEKDAY, "weeks_after": 1})), id="weeks-after-1"),
    pytest.param(_doc(_exact(day={**WEEKDAY, "weeks_after": 8})), id="weeks-after-8"),
]

INVALID = [
    pytest.param(_doc(meeting_dict(time="10:00")), id="kind-none-with-time"),
    pytest.param(_doc(meeting_dict(part_of_day="noon")), id="kind-none-with-part"),
    pytest.param(_doc(meeting_dict(qualifier="at")), id="kind-none-with-qualifier"),
    pytest.param(_doc(meeting_dict(raw_phrase="salı")), id="kind-none-with-phrase"),
    pytest.param(_doc(meeting_dict(day=WEEKDAY)), id="kind-none-with-day"),
    pytest.param(
        _doc(_exact(day=day_dict(type=DayType.WEEKDAY.value))), id="weekday-type-without-weekday"
    ),
    pytest.param(
        _doc(_exact(day=day_dict(type=DayType.DATE.value, month=11))), id="date-type-without-day"
    ),
    pytest.param(_doc(_exact(time="24:00")), id="time-24-00"),
    pytest.param(_doc(_exact(time="9:00")), id="time-9-00"),
    pytest.param(_doc(_exact(time="10:60")), id="time-10-60"),
    pytest.param(_doc(_exact(day={**WEEKDAY, "week_offset": 9})), id="week-offset-9"),
    pytest.param(_doc(_exact(day={**WEEKDAY, "week_offset": -1})), id="week-offset-negative"),
    pytest.param(_doc(_exact(day={**WEEKDAY, "weeks_after": 0})), id="weeks-after-0"),
    pytest.param(_doc(_exact(day={**WEEKDAY, "weeks_after": 9})), id="weeks-after-9"),
    pytest.param(
        _doc(_exact(day={**WEEKDAY, "week_offset": 1, "weeks_after": 1})),
        id="weeks-after-with-week-offset",
    ),
    pytest.param(_doc(_exact(day={**DATE, "weeks_after": 1})), id="weeks-after-on-a-date"),
    pytest.param(
        _doc(_exact(day=day_dict(type=DayType.TOMORROW.value, weeks_after=1))),
        id="weeks-after-on-tomorrow",
    ),
    pytest.param(_doc(_exact(day={**DATE, "month": 13})), id="month-13"),
    pytest.param(_doc(_exact(day={**DATE, "day": 32})), id="day-32"),
    pytest.param(_doc(_exact(day={**DATE, "day": 0})), id="day-0"),
    pytest.param(_doc(complaint={"present": True, "summary": None}), id="present-no-summary"),
    pytest.param(_doc(complaint={"present": True, "summary": "  "}), id="present-blank-summary"),
    pytest.param(
        _doc(complaint={"present": False, "summary": "Billed twice."}), id="absent-with-summary"
    ),
    pytest.param(_doc(complaint=complaint_dict("x" * 501)), id="summary-501-chars"),
    pytest.param(_doc(_exact(raw_phrase="x" * 201)), id="phrase-201-chars"),
    pytest.param(_doc(_exact(kind="maybe")), id="unknown-kind"),
    pytest.param(_doc(_exact(part_of_day="midnight")), id="unknown-part-of-day"),
    pytest.param(_extra(()), id="extra-top-level-key"),
    pytest.param(_extra(("meeting",)), id="extra-meeting-key"),
    pytest.param(_extra(("meeting", "day")), id="extra-day-key"),
    pytest.param(_extra(("complaint",)), id="extra-complaint-key"),
]


def test_valid_reply_round_trips() -> None:
    assert CallExtraction.model_validate_json(REPLY.model_dump_json()) == REPLY
    assert REPLY.has_meeting is True
    assert REPLY.complaint.present is True


@pytest.mark.parametrize("document", VALID_VARIANTS)
def test_valid_variants_round_trip(document: dict[str, Any]) -> None:
    parsed = CallExtraction.model_validate(document)

    assert CallExtraction.model_validate_json(parsed.model_dump_json()) == parsed
    assert parsed.model_dump(mode="json") == document


@pytest.mark.parametrize("document", INVALID)
def test_cross_field_rules(document: dict[str, Any]) -> None:
    with pytest.raises(ValidationError) as excinfo:
        CallExtraction.model_validate(document)

    assert "input_value" not in str(excinfo.value)


def test_validation_errors_never_echo_the_input() -> None:
    document = reply_dict(summary=f"summary {MARKER}", phrase=f"phrase {MARKER}")
    document["meeting"]["time"] = f"time {MARKER}"

    with pytest.raises(ValidationError) as excinfo:
        CallExtraction.model_validate(document)
    with pytest.raises(ValidationError) as from_json:
        CallExtraction.model_validate_json(f'{{"meeting": "{MARKER}"}}')

    assert MARKER not in str(excinfo.value)
    assert MARKER not in str(from_json.value)


def test_models_are_frozen() -> None:
    with pytest.raises(ValidationError):
        setattr(REPLY.meeting, "time", "05:00")  # noqa: B010 - the frozen model must refuse it


def test_schema_is_strict() -> None:
    assert EXTRACTION_SCHEMA_NAME == "call_extraction"
    assert set(EXTRACTION_JSON_SCHEMA["properties"]) == {"meeting", "complaint"}
    objects: list[dict[str, Any]] = []
    enums: list[frozenset[Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "properties" in node:
                objects.append(node)
            if "enum" in node:
                enums.append(frozenset(value for value in node["enum"] if value is not None))
            for child in node.values():
                walk(child)
        elif isinstance(node, list):
            for child in node:
                walk(child)

    walk(EXTRACTION_JSON_SCHEMA)

    assert len(objects) >= 4  # noqa: PLR2004 - top, meeting, day, complaint
    day_fields = EXTRACTION_JSON_SCHEMA["properties"]["meeting"]["properties"]["day"]["properties"]
    assert set(day_fields) == {"type", "weekday", "week_offset", "day", "month", "weeks_after"}
    for node in objects:
        assert node["additionalProperties"] is False
        assert set(node["required"]) == set(node["properties"])
    expected = [
        {"exact", "window", "asap", "none"},
        {member.value for member in DayType},
        {member.value for member in Weekday},
        {"morning", "noon", "afternoon", "evening"},
        {"at", "after", "before"},
    ]
    for values in expected:
        assert frozenset(values) in enums, sorted(values)


PROMPT_VERSION = 4  # 2: the day-field definitions; 3: the English prompt; 4: weeks_after


def test_prompt_states_the_key_rules() -> None:
    prompt = extraction_prompt("tr").lower()

    for phrase in ("turkish", "[name]", "final", "hh:mm", "am/pm", "invent"):
        assert phrase in prompt, phrase
    assert EXTRACTOR_VERSION == PROMPT_VERSION


def test_prompt_defines_the_day_fields() -> None:
    prompt = extraction_prompt("tr")

    for phrase in (
        "`week_offset` is null for a bare weekday",
        "1 for haftaya",
        "`day_after`",
        "`this_week`",
        "`day` and `month`",
    ):
        assert phrase in prompt, phrase


def test_weeks_after_may_be_left_out() -> None:
    day = day_dict(type=DayType.WEEKDAY.value, weekday=Weekday.FRIDAY.value)
    del day["weeks_after"]

    parsed = CallExtraction.model_validate(_doc(_exact(day=day)))

    assert parsed.meeting.day.weeks_after is None


def test_empty_extraction() -> None:
    empty = CallExtraction.empty()

    assert empty.has_meeting is False
    assert empty.meeting.kind == "none"
    assert empty.meeting.day.type is DayType.NONE
    assert empty.complaint.present is False
    assert empty.complaint.summary is None
    assert CallExtraction.model_validate(empty.model_dump(mode="json")) == empty


def test_requests_hide_text() -> None:
    request = ExtractRequest(UUID(int=1), f"merhaba {MARKER}", "tr")

    assert MARKER not in repr(request)
    assert request.text.endswith(MARKER)


def test_extract_model_is_pure() -> None:
    path = REPO_ROOT / "src" / "voxrelay" / "llm" / "extract_model.py"
    banned = {"psycopg", "httpx", "os", "socket", "logging"}

    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            assert not banned & {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in banned
