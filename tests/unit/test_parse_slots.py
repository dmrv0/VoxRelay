"""Task 5.3: `parse_slots` and `format_slot_start` on the real mock calendar."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from tests.unit.calendar_fixture import CAL, raw_calendar
from voxrelay.scheduling.choose_slot import format_slot_start, parse_slots

PLUS3 = timedelta(hours=3)
N_SLOTS = 120
N_PREBOOKED = 6
PREBOOKED = {
    "2027-03-05T13:00:00+03:00",
    "2027-03-08T12:00:00+03:00",
    "2027-03-08T13:00:00+03:00",
    "2027-03-09T15:00:00+03:00",
    "2027-03-09T16:00:00+03:00",
    "2027-03-11T09:00:00+03:00",
}


def test_real_calendar() -> None:
    assert len(CAL) == N_SLOTS
    assert {format_slot_start(s.start) for s in CAL if not s.available} == PREBOOKED
    assert sum(1 for s in CAL if not s.available) == N_PREBOOKED
    for s in CAL:
        assert s.start.tzinfo is not None
        assert s.start.utcoffset() == PLUS3
        assert s.end.utcoffset() == PLUS3
        assert s.end > s.start


def test_format_round_trip() -> None:
    raw_starts = {s["start"] for s in raw_calendar()["slots"]}
    assert len(raw_starts) == N_SLOTS
    assert {format_slot_start(s.start) for s in CAL} == raw_starts
    assert format_slot_start(datetime(2027, 3, 9, 12, 0, tzinfo=UTC)) == "2027-03-09T15:00:00+03:00"


def _slot(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "start": "2027-03-09T15:00:00+03:00",
        "end": "2027-03-09T16:00:00+03:00",
        "available": True,
    }
    base.update(over)
    return base


def _drop(key: str) -> dict[str, Any]:
    s = _slot()
    del s[key]
    return s


SECRET = "SECRET-VALUE-XYZ"  # noqa: S105
MALFORMED: list[Any] = [
    {},
    {"timezone": "Europe/Istanbul"},
    {"slots": "not-a-list"},
    {"slots": {"a": 1}},
    {"slots": None},
    {"slots": [_drop("start")]},
    {"slots": [_drop("end")]},
    {"slots": [_drop("available")]},
    {"slots": [_slot(start="2027-03-09T15:00:00")]},
    {"slots": [_slot(end="2027-03-09T16:00:00")]},
    {"slots": [_slot(start=SECRET)]},
    {"slots": [_slot(end=SECRET)]},
    {"slots": [_slot(start=123)]},
    {"slots": [_slot(available="true")]},
    {"slots": [_slot(available=1)]},
    {"slots": [_slot(available=None)]},
    {"slots": ["not-a-dict"]},
    {"slots": [_slot(), _drop("start")]},
    {"slots": [_slot(end="2027-03-09T15:00:00+03:00")]},
    {"slots": [_slot(end="2027-03-09T14:00:00+03:00")]},
    "not-a-mapping",
    None,
]


@pytest.mark.parametrize("payload", MALFORMED)
def test_malformed_payload(payload: Any) -> None:
    with pytest.raises(ValueError, match="invalid slots payload") as exc:
        parse_slots(payload)
    assert str(exc.value) == "invalid slots payload"
    assert SECRET not in str(exc.value)


def test_empty_slots_list_is_valid() -> None:
    assert parse_slots({"timezone": "Europe/Istanbul", "slots": []}) == ()
