"""Task 5.2: `resolve_request` turns a `MeetingIntent` into a concrete Istanbul time or window.

Every case resolves against the call's `recorded_at`, never the clock. Data is synthetic.
"""

import ast
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.unit.meeting_intents import Kind, day_spec, make_intent
from voxrelay.llm.extract_model import DayType, MeetingIntent
from voxrelay.scheduling.model import ISTANBUL, RequestedWindow, RequestKind, Unresolved
from voxrelay.scheduling.resolve import resolve_request

C1 = datetime.fromisoformat("2027-03-05T11:10+03:00")  # Friday
C0 = datetime.fromisoformat("2027-03-05T08:55+03:00")
CM = datetime.fromisoformat("2027-03-08T09:00+03:00")  # Monday
CY = datetime.fromisoformat("2027-12-30T10:00+03:00")
CW = datetime.fromisoformat("2027-03-10T09:00+03:00")  # Wednesday
CN = datetime.fromisoformat("2029-03-05T11:10+03:00")  # no leap year this year or the next
BRIEF_ROWS = 41
RESOLVE_PY = Path(__file__).resolve().parents[2] / "src/voxrelay/scheduling/resolve.py"
FORBIDDEN_IMPORTS = {"psycopg", "httpx", "os", "socket", "logging"}


def at(month: int, day: int, hour: int = 0, minute: int = 0, year: int = 2027) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=ISTANBUL)


def exact(moment: datetime) -> RequestedWindow:
    return RequestedWindow(RequestKind.EXACT, moment, None)


def window(start: datetime, end: datetime) -> RequestedWindow:
    return RequestedWindow(RequestKind.WINDOW, start, end)


def whole_day(month: int, day: int, year: int = 2027) -> RequestedWindow:
    """`window[D 00:00, D+1 00:00)`."""
    start = at(month, day, year=year)
    return window(start, start + timedelta(days=1))


ASAP = RequestedWindow(RequestKind.ASAP, None, None)


@dataclass(frozen=True)
class Case:
    call: datetime
    intent: MeetingIntent
    expected: RequestedWindow | Unresolved | None


def _weekday(name: str, offset: int | None = None) -> Any:
    return day_spec("weekday", weekday=name, offset=offset)


CASES: dict[str, Case] = {
    "sali_dortte": Case(
        C1, make_intent(day=_weekday("tuesday"), time="04:00"), exact(at(3, 9, 16))
    ),
    "pazartesi_ogleden_sonra": Case(
        C1,
        make_intent("window", _weekday("monday"), part="afternoon"),
        window(at(3, 8, 13), at(3, 8, 18)),
    ),
    "yarin_iki": Case(C1, make_intent(day=day_spec("tomorrow"), time="02:00"), exact(at(3, 6, 14))),
    "bugun_bir": Case(C1, make_intent(day=day_spec("today"), time="01:00"), exact(at(3, 5, 13))),
    "bugun_on_past": Case(
        C1, make_intent(day=day_spec("today"), time="10:00"), exact(at(3, 5, 10))
    ),
    "persembe_sabah": Case(
        C1,
        make_intent("window", _weekday("thursday"), part="morning"),
        window(at(3, 11, 10), at(3, 11, 12)),
    ),
    "asap": Case(C0, make_intent("asap"), ASAP),
    "pazartesi_12de": Case(
        C1, make_intent(day=_weekday("monday"), time="12:00"), exact(at(3, 8, 12))
    ),
    "mart_19_aksam_6": Case(
        C1,
        make_intent(day=day_spec("date", day=19, month=3), time="06:00", part="evening"),
        exact(at(3, 19, 18)),
    ),
    "cumartesi": Case(C1, make_intent("window", _weekday("saturday")), whole_day(3, 6)),
    "haftaya_sali_friday": Case(
        C1, make_intent(day=_weekday("tuesday", 1), time="04:00"), exact(at(3, 9, 16))
    ),
    "sali_monday": Case(CM, make_intent("window", _weekday("tuesday")), whole_day(3, 9)),
    "haftaya_sali_monday": Case(
        CM, make_intent("window", _weekday("tuesday", 1)), whole_day(3, 16)
    ),
    "cuma_on_friday": Case(C1, make_intent("window", _weekday("friday")), whole_day(3, 12)),
    "obur_gun": Case(C1, make_intent("window", day_spec("day_after")), window(at(3, 7), at(3, 8))),
    "sabah_7": Case(
        C1,
        make_intent(day=day_spec("today"), time="07:00", part="morning"),
        exact(at(3, 5, 7)),
    ),
    "aksam_8": Case(
        C1,
        make_intent(day=day_spec("today"), time="08:00", part="evening"),
        exact(at(3, 5, 20)),
    ),
    "oglen_1": Case(
        C1,
        make_intent(day=day_spec("today"), time="01:00", part="noon"),
        exact(at(3, 5, 13)),
    ),
    "saat_8_bare": Case(C1, make_intent(day=day_spec("today"), time="08:00"), exact(at(3, 5, 8))),
    "saat_12_bare": Case(C1, make_intent(day=day_spec("today"), time="12:00"), exact(at(3, 5, 12))),
    "saat_14_30": Case(
        C1, make_intent(day=day_spec("today"), time="14:30"), exact(at(3, 5, 14, 30))
    ),
    "after_3": Case(
        C1,
        make_intent("window", _weekday("tuesday"), time="03:00", qualifier="after"),
        window(at(3, 9, 15), at(3, 10)),
    ),
    "before_12": Case(
        C1,
        make_intent("window", _weekday("tuesday"), time="12:00", qualifier="before"),
        window(at(3, 9), at(3, 9, 12)),
    ),
    "part_no_day": Case(
        C1, make_intent("window", part="afternoon"), window(at(3, 5, 13), at(3, 5, 18))
    ),
    "time_no_day": Case(C1, make_intent(time="03:00"), exact(at(3, 5, 15))),
    "this_week": Case(C1, make_intent("window", day_spec("this_week")), window(at(3, 5), at(3, 8))),
    "next_week_part": Case(
        C1,
        make_intent("window", day_spec("next_week"), part="afternoon"),
        window(at(3, 8), at(3, 15)),
    ),
    # PLAN section 8 rule 7: a weekday this week that is already past is the next occurrence.
    "offset_0_past": Case(C1, make_intent("window", _weekday("tuesday", 0)), whole_day(3, 9)),
    "offset_0_past_timed": Case(
        C1, make_intent(day=_weekday("monday", 0), time="04:00"), exact(at(3, 8, 16))
    ),
    "offset_0_today": Case(C1, make_intent("window", _weekday("friday", 0)), whole_day(3, 5)),
    "offset_0_later_this_week": Case(
        C0, make_intent("window", _weekday("saturday", 0)), whole_day(3, 6)
    ),
    "offset_0_monday_call_tuesday": Case(
        CM, make_intent("window", _weekday("tuesday", 0)), whole_day(3, 9)
    ),
    "offset_0_earlier_in_week": Case(
        CW, make_intent("window", _weekday("tuesday", 0)), whole_day(3, 16)
    ),
    "offset_2_weekday": Case(C1, make_intent("window", _weekday("tuesday", 2)), whole_day(3, 16)),
    "date_no_month": Case(C1, make_intent("window", day_spec("date", day=2)), whole_day(4, 2)),
    "date_past_month": Case(
        C1, make_intent("window", day_spec("date", day=5, month=1)), whole_day(1, 5, 2028)
    ),
    "date_invalid": Case(
        C1, make_intent("window", day_spec("date", day=31, month=4)), Unresolved("invalid_date")
    ),
    "date_feb_29": Case(
        CN, make_intent("window", day_spec("date", day=29, month=2)), Unresolved("invalid_date")
    ),
    "new_year": Case(
        CY, make_intent(day=day_spec("day_after"), time="03:00"), exact(at(1, 1, 15, year=2028))
    ),
    "kind_exact_nothing": Case(C1, make_intent("exact"), ASAP),
    "none": Case(C1, make_intent("none"), None),
}


@pytest.mark.parametrize("case_id", list(CASES))
def test_resolve_request(case_id: str) -> None:
    case = CASES[case_id]

    assert resolve_request(case.intent, case.call) == case.expected


def test_table_has_every_brief_row() -> None:
    assert len(CASES) == BRIEF_ROWS


def test_recorded_at_utc_is_converted() -> None:
    tomorrow = make_intent("window", day_spec("tomorrow"))

    late = resolve_request(tomorrow, datetime(2027, 3, 5, 20, 30, tzinfo=UTC))
    after_midnight = resolve_request(tomorrow, datetime(2027, 3, 5, 21, 30, tzinfo=UTC))

    assert late == whole_day(3, 6)
    assert after_midnight == whole_day(3, 7)


def test_naive_recorded_at_rejected() -> None:
    naive = datetime(2027, 3, 5, 11, 10)

    with pytest.raises(ValueError, match=r"^[^0-9]*$") as caught:
        resolve_request(make_intent("asap"), naive)

    assert "2027" not in str(caught.value)


def _calls(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call):
            func = node.func
            names.add(func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", ""))
    return names


def test_never_uses_now() -> None:
    assert not {"now", "today", "utcnow", "time", "monotonic"} & _calls(RESOLVE_PY)


def test_resolve_is_pure() -> None:
    imported: set[str] = set()
    for node in ast.walk(ast.parse(RESOLVE_PY.read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])

    assert not imported & FORBIDDEN_IMPORTS


def test_window_model_validation() -> None:
    naive = datetime(2027, 3, 9, 16, 0)
    start = at(3, 9, 16)
    bad: list[tuple[RequestKind, datetime | None, datetime | None]] = [
        (RequestKind.EXACT, naive, None),
        (RequestKind.WINDOW, start, None),
        (RequestKind.WINDOW, start, start),
        (RequestKind.WINDOW, start, at(3, 9, 15)),
        (RequestKind.WINDOW, naive, at(3, 10)),
        (RequestKind.WINDOW, start, datetime(2027, 3, 10)),
        (RequestKind.EXACT, start, at(3, 9, 17)),
        (RequestKind.EXACT, None, None),
        (RequestKind.ASAP, start, None),
        (RequestKind.ASAP, None, start),
    ]

    for kind, first, last in bad:
        with pytest.raises(ValueError):
            RequestedWindow(kind, first, last)


_DAY_TYPES = [t.value for t in DayType if t not in (DayType.WEEKDAY, DayType.DATE)]
_days = st.one_of(
    st.sampled_from(_DAY_TYPES).map(day_spec),
    st.builds(
        lambda weekday, offset: day_spec("weekday", weekday=weekday, offset=offset),
        st.sampled_from(
            ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        ),
        st.one_of(st.none(), st.integers(0, 8)),
    ),
    st.builds(
        lambda day, month: day_spec("date", day=day, month=month),
        st.integers(1, 31),
        st.one_of(st.none(), st.integers(1, 12)),
    ),
)
_times = st.one_of(
    st.none(),
    st.builds("{:02d}:{:02d}".format, st.integers(0, 23), st.integers(0, 59)),
)
_kinds: st.SearchStrategy[Kind] = st.sampled_from(["exact", "window", "asap"])


@given(
    kind=_kinds,
    day=_days,
    time=_times,
    part=st.sampled_from([None, "morning", "noon", "afternoon", "evening"]),
    qualifier=st.sampled_from([None, "at", "after", "before"]),
    recorded=st.datetimes(
        min_value=datetime(2027, 1, 1), max_value=datetime(2027, 12, 31), timezones=st.just(UTC)
    ),
)
def test_results_are_aware_istanbul(  # noqa: PLR0913, PLR0917 - one argument per strategy
    kind: Kind, day: Any, time: str | None, part: Any, qualifier: Any, recorded: datetime
) -> None:
    intent = make_intent(kind, day, time, part, qualifier)

    result = resolve_request(intent, recorded)

    if isinstance(result, RequestedWindow):
        for moment in (result.start, result.end):
            if moment is not None:
                assert moment.tzinfo == ISTANBUL
        if result.kind is RequestKind.WINDOW:
            assert result.start is not None
            assert result.end is not None
            assert result.end > result.start
    else:
        assert result is None or result == Unresolved("invalid_date")
