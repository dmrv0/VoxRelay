"""English language pack: `resolve_request` on the intents the English extraction prompt prescribes.

The resolver is language-neutral; these cases pin what it does with the fields the English prompt
asks for (`llm/extract_model.py`), so a prompt sentence and the resolver cannot drift apart
silently. Calls are on Friday 2027-03-05 (C1) or Monday 2027-03-08 (CM), Europe/Istanbul.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pytest

from tests.unit.meeting_intents import day_spec, make_intent
from tests.unit.test_resolve_request import C1, CM, CW, at, exact, window
from voxrelay.llm.extract_model import MeetingIntent
from voxrelay.scheduling.model import RequestedWindow
from voxrelay.scheduling.resolve import resolve_request


@dataclass(frozen=True)
class Case:
    call: datetime
    intent: MeetingIntent
    expected: RequestedWindow


def _weekday(name: str, offset: int | None = None, *, weeks_after: int | None = None) -> Any:
    return day_spec("weekday", weekday=name, offset=offset, weeks_after=weeks_after)


CASES: dict[str, Case] = {
    # "next Tuesday at 4 pm": a bare weekday (owner's decision), 4 pm is 16:00.
    "next_tuesday_4pm_on_friday": Case(
        C1, make_intent(day=_weekday("tuesday"), time="16:00"), exact(at(3, 9, 16))
    ),
    "next_tuesday_4pm_on_monday": Case(
        CM, make_intent(day=_weekday("tuesday"), time="16:00"), exact(at(3, 9, 16))
    ),
    # "Tuesday next week" / "next week Tuesday": week_offset 1, the Tuesday of next week.
    "tuesday_next_week_on_friday": Case(
        C1, make_intent(day=_weekday("tuesday", 1), time="16:00"), exact(at(3, 9, 16))
    ),
    "tuesday_next_week_on_monday": Case(
        CM, make_intent(day=_weekday("tuesday", 1), time="16:00"), exact(at(3, 16, 16))
    ),
    # "a week on Tuesday" / "Tuesday week": weeks_after 1, a week after the coming Tuesday,
    # whatever the day of the call (week_offset cannot say this from Wednesday on).
    "a_week_on_tuesday_on_friday": Case(
        C1, make_intent(day=_weekday("tuesday", weeks_after=1), time="16:00"), exact(at(3, 16, 16))
    ),
    "a_week_on_tuesday_on_monday": Case(
        CM, make_intent(day=_weekday("tuesday", weeks_after=1), time="16:00"), exact(at(3, 16, 16))
    ),
    "a_week_on_tuesday_on_wednesday": Case(
        CW, make_intent(day=_weekday("tuesday", weeks_after=1), time="16:00"), exact(at(3, 23, 16))
    ),
    "a_week_on_friday_on_wednesday": Case(
        CW, make_intent(day=_weekday("friday", weeks_after=1), time="16:00"), exact(at(3, 19, 16))
    ),
    # "a fortnight on Tuesday": weeks_after 2.
    "a_fortnight_on_tuesday_on_friday": Case(
        C1, make_intent(day=_weekday("tuesday", weeks_after=2), time="16:00"), exact(at(3, 23, 16))
    ),
    "a_week_on_tuesday_morning": Case(
        C1,
        make_intent("window", _weekday("tuesday", weeks_after=1), part="morning"),
        window(at(3, 16, 10), at(3, 16, 12)),
    ),
    # "7 am" is 07:00 with part_of_day morning: the morning keeps it at 07:00 ...
    "tomorrow_7am_morning": Case(
        C1, make_intent(day=day_spec("tomorrow"), time="07:00", part="morning"), exact(at(3, 6, 7))
    ),
    # ... while a bare 07:00 is read as business hours (19:00): why the prompt asks for morning.
    "tomorrow_bare_seven": Case(
        C1, make_intent(day=day_spec("tomorrow"), time="07:00"), exact(at(3, 6, 19))
    ),
    "tomorrow_8am_morning": Case(
        C1, make_intent(day=day_spec("tomorrow"), time="08:00", part="morning"), exact(at(3, 6, 8))
    ),
    # "the day after tomorrow in the afternoon": day_after, the afternoon window.
    "day_after_afternoon": Case(
        C1,
        make_intent("window", day_spec("day_after"), part="afternoon"),
        window(at(3, 7, 13), at(3, 7, 18)),
    ),
    # "Friday at half past two" (said on a Friday: the next Friday): 02:30 is 14:30.
    "friday_half_past_two": Case(
        C1, make_intent(day=_weekday("friday"), time="02:30"), exact(at(3, 12, 14, 30))
    ),
    # "quarter to five" is 04:45, "four" with no am/pm is 04:00: business hours, afternoon.
    "tomorrow_quarter_to_five": Case(
        C1, make_intent(day=day_spec("tomorrow"), time="04:45"), exact(at(3, 6, 16, 45))
    ),
    "tomorrow_four": Case(
        C1, make_intent(day=day_spec("tomorrow"), time="04:00"), exact(at(3, 6, 16))
    ),
    "tomorrow_noon": Case(
        C1, make_intent(day=day_spec("tomorrow"), time="12:00"), exact(at(3, 6, 12))
    ),
    "today_4pm": Case(C1, make_intent(day=day_spec("today"), time="16:00"), exact(at(3, 5, 16))),
    # "next week" alone and "this week": windows over the week.
    "next_week": Case(
        C1, make_intent("window", day_spec("next_week")), window(at(3, 8), at(3, 15))
    ),
    "this_week": Case(C1, make_intent("window", day_spec("this_week")), window(at(3, 5), at(3, 8))),
    # "Tuesday morning" / "Monday evening": part_of_day windows.
    "tuesday_morning": Case(
        C1,
        make_intent("window", _weekday("tuesday"), part="morning"),
        window(at(3, 9, 10), at(3, 9, 12)),
    ),
    "monday_evening": Case(
        C1,
        make_intent("window", _weekday("monday"), part="evening"),
        window(at(3, 8, 16), at(3, 8, 18)),
    ),
}


@pytest.mark.parametrize("case_id", list(CASES))
def test_resolve_english_intent(case_id: str) -> None:
    case = CASES[case_id]

    assert resolve_request(case.intent, case.call) == case.expected
