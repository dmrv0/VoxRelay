"""Resolve a spoken `MeetingIntent` to a concrete Istanbul time or window (pure, Task 5.2).

Everything is measured against the call's `recorded_at`, never the clock. Rules: PLAN section 8
and docs/tasks/52-resolve-request.md.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Final

from voxrelay.llm.extract_model import DayType, MeetingIntent, Weekday
from voxrelay.scheduling.model import ISTANBUL, RequestedWindow, RequestKind, Unresolved

_WEEKDAYS: Final = {day: index for index, day in enumerate(Weekday)}
_PARTS: Final = {"morning": (10, 12), "noon": (12, 14), "afternoon": (13, 18), "evening": (16, 18)}
_ASAP: Final = RequestedWindow(RequestKind.ASAP, None, None)
_INVALID: Final = Unresolved("invalid_date")
_DAYS_IN_WEEK: Final = 7


@dataclass(frozen=True)
class _Span:
    first: date
    last: date  # inclusive
    single: bool


def _at(day: date, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(day.year, day.month, day.day, hour, minute, tzinfo=ISTANBUL)


def _single(day: date) -> _Span:
    return _Span(day, day, True)


def _monday(day: date) -> date:
    return day - timedelta(days=day.weekday())


def _weekday_span(intent: MeetingIntent, c: date) -> _Span:
    spec = intent.day
    assert spec.weekday is not None  # noqa: S101 - guaranteed by DaySpec validation
    index = _WEEKDAYS[spec.weekday]
    if spec.week_offset is None:
        ahead = (index - c.weekday() - 1) % _DAYS_IN_WEEK + 1
        return _single(c + timedelta(days=ahead, weeks=spec.weeks_after or 0))
    found = _monday(c) + timedelta(weeks=spec.week_offset, days=index)
    if found < c:  # a weekday of this week that has passed is the next one (PLAN section 8 rule 7)
        found += timedelta(weeks=1)
    return _single(found)


def _make_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _date_span(intent: MeetingIntent, c: date) -> _Span | Unresolved:
    spec = intent.day
    assert spec.day is not None  # noqa: S101 - guaranteed by DaySpec validation
    found = _make_date(c.year, spec.month or c.month, spec.day)
    if found is None:
        return _INVALID
    if found >= c:
        return _single(found)
    if spec.month is None:
        year, month = (c.year + 1, 1) if c.month == 12 else (c.year, c.month + 1)  # noqa: PLR2004
    else:
        year, month = c.year + 1, spec.month
    rolled = _make_date(year, month, spec.day)
    return _INVALID if rolled is None else _single(rolled)


def _span(intent: MeetingIntent, c: date) -> _Span | Unresolved | None:
    kind = intent.day.type
    if kind is DayType.NONE:
        return None
    if kind is DayType.WEEKDAY:
        return _weekday_span(intent, c)
    if kind is DayType.DATE:
        return _date_span(intent, c)
    if kind is DayType.THIS_WEEK:
        return _Span(c, _monday(c) + timedelta(days=6), False)
    if kind is DayType.NEXT_WEEK:
        start = _monday(c) + timedelta(weeks=1)
        return _Span(start, start + timedelta(days=6), False)
    offset = {DayType.TODAY: 0, DayType.TOMORROW: 1}.get(kind, 2)
    return _single(c + timedelta(days=offset))


def _hour(hour: int, part: str | None) -> int:
    if part in ("afternoon", "evening") and 1 <= hour <= 11:  # noqa: PLR2004
        return hour + 12
    if part in ("noon", None) and 1 <= hour <= 7:  # noqa: PLR2004
        return hour + 12
    return hour


def _timed(intent: MeetingIntent, day: date) -> RequestedWindow:
    assert intent.time is not None  # noqa: S101 - caller checked
    hour_text, minute_text = intent.time.split(":")
    hour, minute = _hour(int(hour_text), intent.part_of_day), int(minute_text)
    moment = _at(day, hour, minute)
    midnight, next_midnight = _at(day), _at(day + timedelta(days=1))
    if intent.qualifier == "after":
        return RequestedWindow(RequestKind.WINDOW, moment, next_midnight)
    if intent.qualifier == "before":
        end = moment if moment > midnight else next_midnight
        return RequestedWindow(RequestKind.WINDOW, midnight, end)
    return RequestedWindow(RequestKind.EXACT, moment, None)


def _untimed(intent: MeetingIntent, span: _Span | None, c: date) -> RequestedWindow:
    part = intent.part_of_day
    if part is not None:
        first, last = _PARTS[part]
        day = c if span is None else span.first
        return RequestedWindow(RequestKind.WINDOW, _at(day, first), _at(day, last))
    if span is None:
        return _ASAP
    return RequestedWindow(RequestKind.WINDOW, _at(span.first), _at(span.first + timedelta(days=1)))


def resolve_request(
    intent: MeetingIntent, recorded_at: datetime
) -> RequestedWindow | Unresolved | None:
    """The requested time of `intent` for a call recorded at `recorded_at` (aware)."""
    if recorded_at.utcoffset() is None:
        raise ValueError("recorded_at must be timezone-aware")
    if intent.kind == "none":
        return None
    if intent.kind == "asap":
        return _ASAP
    c = recorded_at.astimezone(ISTANBUL).date()
    span = _span(intent, c)
    if isinstance(span, Unresolved):
        return span
    if span is not None and not span.single:
        return RequestedWindow(
            RequestKind.WINDOW, _at(span.first), _at(span.last + timedelta(days=1))
        )
    if intent.time is not None:
        return _timed(intent, c if span is None else span.first)
    return _untimed(intent, span, c)


def booking_note(window: RequestedWindow) -> str:
    """The frozen, deterministic English note sent with the booking (no personal data)."""
    start, end = window.start, window.end
    if start is None:
        return "Requested as soon as possible"
    if end is None:
        return f"Requested {start:%Y-%m-%d %H:%M} (Europe/Istanbul)"
    if start.date() == end.date():
        return f"Requested window {start:%Y-%m-%d %H:%M}-{end:%H:%M} (Europe/Istanbul)"
    return f"Requested window {start:%Y-%m-%d %H:%M} - {end:%Y-%m-%d %H:%M} (Europe/Istanbul)"
