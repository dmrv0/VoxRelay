"""Task 5.1: the synthetic, already-masked transcript and the replies the extraction tests share.

Everything is fictional. `reply_dict()` returns every field explicitly (nullable ones as `None`),
so a test can break one rule by editing one key and still validate through the production model.
"""

from typing import Any, Final

from tests.extract_text import MARKER, MASKED, PHRASE, SUMMARY
from voxrelay.llm.extract_model import CallExtraction, DayType, Weekday

__all__ = [
    "MARKER",
    "MASKED",
    "PHRASE",
    "REPLY",
    "SUMMARY",
    "complaint_dict",
    "day_dict",
    "fragments",
    "meeting_dict",
    "no_meeting_no_complaint",
    "reply",
    "reply_dict",
    "tuesday_meeting_dict",
]


def day_dict(**overrides: Any) -> dict[str, Any]:
    """A `DaySpec` as JSON: type `none`, every other field null, then `overrides`."""
    day: dict[str, Any] = {
        "type": DayType.NONE.value,
        "weekday": None,
        "week_offset": None,
        "day": None,
        "month": None,
        "weeks_after": None,
    }
    return {**day, **overrides}


def meeting_dict(**overrides: Any) -> dict[str, Any]:
    """A `MeetingIntent` as JSON: kind `none`, every other field null, then `overrides`."""
    meeting: dict[str, Any] = {
        "kind": "none",
        "day": day_dict(),
        "time": None,
        "part_of_day": None,
        "qualifier": None,
        "raw_phrase": None,
    }
    return {**meeting, **overrides}


def tuesday_meeting_dict(phrase: str | None = PHRASE) -> dict[str, Any]:
    """Exact meeting on a Tuesday at `04:00` (the hour as said), as JSON."""
    return meeting_dict(
        kind="exact",
        day=day_dict(type=DayType.WEEKDAY.value, weekday=Weekday.TUESDAY.value),
        time="04:00",
        raw_phrase=phrase,
    )


def complaint_dict(summary: str | None = SUMMARY) -> dict[str, Any]:
    """A `ComplaintIntent` as JSON: present iff `summary` is not `None`."""
    return {"present": summary is not None, "summary": summary}


def reply_dict(*, summary: str | None = SUMMARY, phrase: str | None = PHRASE) -> dict[str, Any]:
    """The standard `REPLY` as JSON; `summary=None` means no complaint."""
    return {"meeting": tuesday_meeting_dict(phrase), "complaint": complaint_dict(summary)}


def reply(*, summary: str | None = SUMMARY, phrase: str | None = PHRASE) -> CallExtraction:
    """The standard fake model answer (meeting on Tuesday 04:00, billed-twice complaint)."""
    return CallExtraction.model_validate(reply_dict(summary=summary, phrase=phrase))


def no_meeting_no_complaint() -> CallExtraction:
    """A second, different answer: nothing agreed, nothing to complain about."""
    return CallExtraction.model_validate(
        {"meeting": meeting_dict(), "complaint": complaint_dict(None)}
    )


def fragments(text: str, size: int = 8) -> tuple[str, ...]:
    """Every `size`-character window of `text` (leak scanning for logs)."""
    return tuple(text[i : i + size] for i in range(len(text) - size + 1))


REPLY: Final = reply()
