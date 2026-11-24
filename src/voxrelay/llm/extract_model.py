"""The `IntentExtractor` protocol and the shape of its answer (pure, Task 5.1).

An extractor reads a recording's masked transcript and reports, in one call, the meeting the
caller agreed to (as said: weekday, hour, never a resolved date) and any complaint, summarised in
English. The system prompt depends on the call's language (`extraction_prompt`); the schema does
not. Nothing here is ever logged: the request's `repr` hides the text and validation errors hide
their input. Bump `EXTRACTOR_VERSION` whenever the prompt or the schema changes.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

EXTRACTOR_VERSION: Final = 4  # 4: `weeks_after`
EXTRACTION_SCHEMA_NAME: Final = "call_extraction"
_TIME_RE: Final = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")
_PHRASE_MAX: Final = 200
_SUMMARY_MAX: Final = 500


class Weekday(StrEnum):
    MONDAY = "monday"
    TUESDAY = "tuesday"
    WEDNESDAY = "wednesday"
    THURSDAY = "thursday"
    FRIDAY = "friday"
    SATURDAY = "saturday"
    SUNDAY = "sunday"


class DayType(StrEnum):
    TODAY = "today"
    TOMORROW = "tomorrow"
    DAY_AFTER = "day_after"
    WEEKDAY = "weekday"
    DATE = "date"
    NEXT_WEEK = "next_week"
    THIS_WEEK = "this_week"
    NONE = "none"


_FROZEN: Final = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
_PartOfDay = Literal["morning", "noon", "afternoon", "evening"]
_Qualifier = Literal["at", "after", "before"]
_Kind = Literal["exact", "window", "asap", "none"]


class DaySpec(BaseModel):
    """A day as the caller said it; resolved against the call's date by `resolve_request`."""

    model_config = _FROZEN

    type: DayType
    weekday: Weekday | None
    week_offset: int | None = Field(ge=0, le=8)
    day: int | None = Field(ge=1, le=31)
    month: int | None = Field(ge=1, le=12)
    # Weeks after the bare weekday (`a week on Tuesday` is 1); a default, so answers stored
    # before `EXTRACTOR_VERSION` 4 still parse.
    weeks_after: int | None = Field(default=None, ge=1, le=8)

    @model_validator(mode="after")
    def _cross_field(self) -> Self:
        is_weekday = self.type is DayType.WEEKDAY
        is_date = self.type is DayType.DATE
        if (self.weekday is not None) != is_weekday:
            raise ValueError("weekday is for weekday days only")
        if self.week_offset is not None and not is_weekday:
            raise ValueError("week_offset is for weekday days only")
        if self.weeks_after is not None and (not is_weekday or self.week_offset is not None):
            raise ValueError("weeks_after is for bare weekdays only")
        if (self.day is not None) != is_date:
            raise ValueError("day is for date days only")
        if self.month is not None and not is_date:
            raise ValueError("month is for date days only")
        return self


class MeetingIntent(BaseModel):
    model_config = _FROZEN

    kind: _Kind
    day: DaySpec
    time: str | None
    part_of_day: _PartOfDay | None
    qualifier: _Qualifier | None
    raw_phrase: str | None = Field(max_length=_PHRASE_MAX)

    @model_validator(mode="after")
    def _cross_field(self) -> Self:
        if self.time is not None and _TIME_RE.fullmatch(self.time) is None:
            raise ValueError("time must be HH:MM")
        if self.kind == "none":
            unset = (self.time, self.part_of_day, self.qualifier, self.raw_phrase)
            if self.day.type is not DayType.NONE or any(v is not None for v in unset):
                raise ValueError("kind none carries no details")
        return self


class ComplaintIntent(BaseModel):
    model_config = _FROZEN

    present: bool
    summary: str | None = Field(max_length=_SUMMARY_MAX)

    @model_validator(mode="after")
    def _cross_field(self) -> Self:
        has_text = self.summary is not None and self.summary.strip() != ""
        if has_text != self.present:
            raise ValueError("summary is required exactly when a complaint is present")
        return self


class CallExtraction(BaseModel):
    """What the model found in one call."""

    model_config = _FROZEN

    meeting: MeetingIntent
    complaint: ComplaintIntent

    @classmethod
    def empty(cls) -> Self:
        """No meeting and no complaint."""
        return cls.model_validate(
            {
                "meeting": {
                    "kind": "none",
                    "day": {
                        "type": "none",
                        "weekday": None,
                        "week_offset": None,
                        "day": None,
                        "month": None,
                        "weeks_after": None,
                    },
                    "time": None,
                    "part_of_day": None,
                    "qualifier": None,
                    "raw_phrase": None,
                },
                "complaint": {"present": False, "summary": None},
            }
        )

    @property
    def has_meeting(self) -> bool:
        return self.meeting.kind != "none"


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


def _strict_object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


# Strict decoding gets types and enums only; ranges, the HH:MM pattern and lengths are checked by
# the models above, and a violation is repaired like any other invalid answer.
def _enum(values: list[str]) -> dict[str, Any]:
    return {"type": "string", "enum": values}


def _int() -> dict[str, Any]:
    return _nullable({"type": "integer"})


_DAY_SCHEMA: Final = _strict_object(
    {
        "type": _enum([member.value for member in DayType]),
        "weekday": _nullable(_enum([member.value for member in Weekday])),
        "week_offset": _int(),
        "day": _int(),
        "month": _int(),
        "weeks_after": _int(),
    }
)
_MEETING_SCHEMA: Final = _strict_object(
    {
        "kind": _enum(["exact", "window", "asap", "none"]),
        "day": _DAY_SCHEMA,
        "time": _nullable({"type": "string"}),
        "part_of_day": _nullable(_enum(["morning", "noon", "afternoon", "evening"])),
        "qualifier": _nullable(_enum(["at", "after", "before"])),
        "raw_phrase": _nullable({"type": "string"}),
    }
)
_COMPLAINT_SCHEMA: Final = _strict_object(
    {
        "present": {"type": "boolean"},
        "summary": _nullable({"type": "string"}),
    }
)
EXTRACTION_JSON_SCHEMA: Final[Mapping[str, Any]] = _strict_object(
    {"meeting": _MEETING_SCHEMA, "complaint": _COMPLAINT_SCHEMA}
)
_TURKISH_EXTRACTION_PROMPT: Final = (
    "You read a transcript of a Turkish customer-service phone call in which personal data was "
    "replaced by placeholders such as [NAME] and [PHONE]. Report two things as JSON. "
    "1) The meeting the caller and the agent agreed on, if any. Report the FINAL time they "
    "settled on, not the first one floated. Say the day as spoken (today, tomorrow, a weekday, "
    "a date, next week) and never invent a date. Day fields: `week_offset` is null for a bare "
    "weekday (the next such day after today) and 1 for haftaya or gelecek hafta; `day_after` is "
    "obur gun (the day after tomorrow); `this_week` is bu hafta and `next_week` is haftaya "
    "without a weekday; for a date give its `day` and `month` as numbers (month null if not "
    "said). Give `time` as HH:MM exactly as said "
    "(saat uc is 03:00; do not guess am/pm). Use `part_of_day` for sabah, ogle, ogleden sonra "
    "or aksam, `qualifier` for 'at', 'after' or 'before', and `raw_phrase` for the words that "
    "state the time. Use kind `exact` for a specific time, `window` for a day or part of a day, "
    "`asap` for as soon as possible, and `none` when no meeting was agreed (all other meeting "
    "fields null, day type none). "
    "2) A complaint, present only for a grievance about the product or service: a summary of "
    "one or two English sentences with no names or numbers (placeholders may stay). "
    "Otherwise present is false and summary is null."
)
_ENGLISH_EXTRACTION_PROMPT: Final = (
    "You read a transcript of an English customer-service phone call in which personal data was "
    "replaced by placeholders such as [NAME] and [PHONE]. Report two things as JSON. "
    "1) The meeting the caller and the agent agreed on, if any. Report the FINAL time they "
    "settled on, not the first one floated. Say the day as spoken (today, tomorrow, a weekday, "
    "a date, next week) and never invent a date. Day fields: next Tuesday, this Tuesday or "
    "Tuesday alone is a bare weekday: `week_offset` null (the next such day after today); "
    "`week_offset` is 1 for Tuesday next week or next week Tuesday (any "
    "weekday likewise); `weeks_after` is 1 for a week on Tuesday, Tuesday week or a week from "
    "Tuesday (a bare weekday, `week_offset` null) and 2 for a fortnight on Tuesday, "
    "`weeks_after` null otherwise; `next_week` is next week without a weekday; `day_after` is "
    "the day after tomorrow; `this_week` is this week; for a date give its `day` and `month` as "
    "numbers (month null if not said). Give `time` as HH:MM on a 24-hour clock: 4 pm is 16:00; "
    "7 am is 07:00 with `part_of_day` morning (give morning with every am time); four with no "
    "am or pm is 04:00 (exactly as said; do not guess am/pm); half past two is 02:30, quarter "
    "to five is 04:45 and noon is 12:00. Use `part_of_day` for morning, noon, afternoon or "
    "evening, `qualifier` for 'at', 'after' or 'before', and `raw_phrase` for the words that "
    "state the time. Use kind `exact` for a specific time, `window` for a day or part of a day, "
    "`asap` for as soon as possible, and `none` when no meeting was agreed (all other meeting "
    "fields null, day type none). "
    "2) A complaint, present only for a grievance about the product or service: a summary of "
    "one or two English sentences with no names or numbers (placeholders may stay). "
    "Otherwise present is false and summary is null."
)
# The system prompt by language pack code (`voxrelay.pii.lang`); the schema is the same for all.
EXTRACTION_SYSTEM_PROMPTS: Final[Mapping[str, str]] = MappingProxyType(
    {"tr": _TURKISH_EXTRACTION_PROMPT, "en": _ENGLISH_EXTRACTION_PROMPT}
)


def extraction_prompt(code: str) -> str:
    """The extraction system prompt for a pack code (`tr`, `en`); `KeyError` for any other."""
    return EXTRACTION_SYSTEM_PROMPTS[code]


@dataclass(frozen=True)
class ExtractRequest:
    """One masked transcript. `recording_id` is for tracing only, never a cache key."""

    recording_id: UUID
    text: str = field(repr=False)
    language: str


class IntentExtractor(Protocol):
    """Finds the meeting and complaint. Failures it understands are `StepError` subclasses."""

    @property
    def provider(self) -> str:
        """`fake` or `groq`."""

    @property
    def model(self) -> str:
        """The model name."""

    def extract(self, request: ExtractRequest) -> CallExtraction:
        """The extraction for `request.text`."""
