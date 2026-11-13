"""Task 5.2: builders for `MeetingIntent` values in the resolver tests (fictional data only)."""

from typing import Literal

from voxrelay.llm.extract_model import DaySpec, DayType, MeetingIntent, Weekday

Kind = Literal["exact", "window", "asap", "none"]
Part = Literal["morning", "noon", "afternoon", "evening"]
Qualifier = Literal["at", "after", "before"]


def day_spec(
    kind: str = "none",
    *,
    weekday: str | None = None,
    offset: int | None = None,
    day: int | None = None,
    month: int | None = None,
) -> DaySpec:
    """`DaySpec` with every field explicit (`kind` is a `DayType` value)."""
    return DaySpec(
        type=DayType(kind),
        weekday=None if weekday is None else Weekday(weekday),
        week_offset=offset,
        day=day,
        month=month,
    )


def make_intent(
    kind: Kind = "exact",
    day: DaySpec | None = None,
    time: str | None = None,
    part: Part | None = None,
    qualifier: Qualifier | None = None,
) -> MeetingIntent:
    return MeetingIntent(
        kind=kind,
        day=day if day is not None else day_spec("none"),
        time=time,
        part_of_day=part,
        qualifier=qualifier,
        raw_phrase=None,
    )
