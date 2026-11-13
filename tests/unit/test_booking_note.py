"""Task 5.2: `booking_note` is a deterministic English template with no PII."""

import re
from datetime import datetime, timedelta

from hypothesis import given
from hypothesis import strategies as st

from voxrelay.scheduling.model import ISTANBUL, RequestedWindow, RequestKind
from voxrelay.scheduling.resolve import booking_note


def at(month: int, day: int, hour: int = 0, year: int = 2027) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=ISTANBUL)


def test_exact_note() -> None:
    window = RequestedWindow(RequestKind.EXACT, at(3, 9, 16), None)

    assert booking_note(window) == "Requested 2027-03-09 16:00 (Europe/Istanbul)"


def test_single_day_window_note() -> None:
    window = RequestedWindow(RequestKind.WINDOW, at(3, 8, 13), at(3, 8, 18))

    assert booking_note(window) == "Requested window 2027-03-08 13:00-18:00 (Europe/Istanbul)"


def test_multi_day_window_note() -> None:
    window = RequestedWindow(RequestKind.WINDOW, at(3, 8), at(3, 15))

    assert booking_note(window) == (
        "Requested window 2027-03-08 00:00 - 2027-03-15 00:00 (Europe/Istanbul)"
    )


def test_asap_note() -> None:
    window = RequestedWindow(RequestKind.ASAP, None, None)

    assert booking_note(window) == "Requested as soon as possible"


def test_equal_inputs_give_equal_bytes() -> None:
    first = RequestedWindow(RequestKind.EXACT, at(3, 9, 16), None)
    second = RequestedWindow(RequestKind.EXACT, at(3, 9, 16), None)

    assert booking_note(first).encode() == booking_note(second).encode()


_moments = st.datetimes(
    min_value=datetime(2027, 1, 1), max_value=datetime(2028, 12, 31), timezones=st.just(ISTANBUL)
)


@given(
    start=_moments,
    length_minutes=st.integers(1, 60 * 24 * 14),
    kind=st.sampled_from(["x", "w", "a"]),
)
def test_note_has_no_long_digit_runs_or_brackets(
    start: datetime, length_minutes: int, kind: str
) -> None:
    if kind == "x":
        window = RequestedWindow(RequestKind.EXACT, start, None)
    elif kind == "w":
        end = start + timedelta(minutes=length_minutes)
        window = RequestedWindow(RequestKind.WINDOW, start, end)
    else:
        window = RequestedWindow(RequestKind.ASAP, None, None)

    note = booking_note(window)

    assert "[" not in note
    assert not re.search(r"\d{7,}", note)
