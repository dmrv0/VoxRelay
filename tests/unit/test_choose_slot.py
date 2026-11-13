"""Task 5.3: deterministic slot choice on the real calendar (PLAN section 8 table + edges)."""

import ast
import math
import random
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.support import REPO_ROOT
from tests.unit.calendar_fixture import CAL
from voxrelay.scheduling.choose_slot import (
    FollowUpReason,
    Slot,
    SlotChoice,
    choose_slot,
    not_before,
)
from voxrelay.scheduling.model import ISTANBUL, RequestedWindow, RequestKind

NO_AFTER = FollowUpReason.NO_SLOT_AFTER_REQUEST
NO_WINDOW = FollowUpReason.NO_SLOT_IN_WINDOW
MAX_BOOKABLE = 114  # 120 slots - 6 prebooked


def at(month: int, day: int, hour: int = 0, minute: int = 0, year: int = 2027) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=ISTANBUL)


def exact(t: datetime) -> RequestedWindow:
    return RequestedWindow(RequestKind.EXACT, t, None)


def window(s: datetime, e: datetime) -> RequestedWindow:
    return RequestedWindow(RequestKind.WINDOW, s, e)


def day(d: datetime) -> RequestedWindow:
    return window(d, d + timedelta(days=1))


ASAP = RequestedWindow(RequestKind.ASAP, None, None)
# The synthetic call day is Friday 2027-03-05 (so "tomorrow" is a Saturday); the calendar has
# hourly starts 09:00-16:00, 2027-03-01..2027-03-19, prebooked 03-05 13:00; 03-08 12:00 and 13:00;
# 03-09 15:00 and 16:00; 03-11 09:00.
C1 = at(3, 5, 11, 10)
C0 = at(3, 5, 8, 55)

# (id, recorded_at, duration_s, window, exclude, expected datetime or reason)
CASES: list[tuple[str, datetime, float, RequestedWindow, tuple[datetime, ...], Any]] = [
    ("sali_dortte", C1, 180, exact(at(3, 9, 16)), (), at(3, 10, 9)),
    ("pazartesi_ogleden_sonra", C1, 180, window(at(3, 8, 13), at(3, 8, 18)), (), at(3, 8, 14)),
    ("yarin_iki", C1, 180, exact(at(3, 6, 14)), (), at(3, 8, 9)),
    ("bugun_bir", C1, 180, exact(at(3, 5, 13)), (), at(3, 5, 14)),
    ("bugun_on_past", C1, 180, exact(at(3, 5, 10)), (), at(3, 5, 12)),
    ("persembe_sabah", C1, 180, window(at(3, 11, 9), at(3, 11, 11)), (), at(3, 11, 10)),
    ("asap_morning", C0, 180, ASAP, (), at(3, 5, 9)),
    ("pazartesi_12de", C1, 180, exact(at(3, 8, 12)), (), at(3, 8, 14)),
    ("mart_19_aksam_6", C1, 180, exact(at(3, 19, 18)), (), NO_AFTER),
    ("cumartesi", C1, 180, day(at(3, 6)), (), NO_WINDOW),
    ("boundary_equal", at(3, 5, 9, 55), 300, ASAP, (), at(3, 5, 11)),
    ("call_inside_slot", at(3, 5, 10, 30), 600, ASAP, (), at(3, 5, 11)),
    ("long_call", C1, 422, exact(at(3, 5, 11)), (), at(3, 5, 12)),
    ("exact_free", C1, 180, exact(at(3, 10, 15)), (), at(3, 10, 15)),
    ("exact_minutes", C1, 180, exact(at(3, 5, 14, 30)), (), at(3, 5, 15)),
    ("exact_before_opening", C1, 180, exact(at(3, 10, 8)), (), at(3, 10, 9)),
    ("exact_evening_rolls", C1, 180, exact(at(3, 10, 20)), (), at(3, 11, 10)),
    (
        "window_partly_past",
        at(3, 5, 15, 30),
        60,
        window(at(3, 5, 13), at(3, 5, 18)),
        (),
        at(3, 5, 16),
    ),
    ("window_all_past", C1, 180, day(at(3, 2)), (), NO_WINDOW),
    (
        "window_end_exclusive",
        C1,
        180,
        window(at(3, 11, 9), at(3, 11, 11)),
        (at(3, 11, 10),),
        NO_WINDOW,
    ),
    ("exclude_rolls_exact", C1, 180, exact(at(3, 9, 14)), (at(3, 9, 14),), at(3, 10, 9)),
    (
        "exclude_utc_instant",
        C1,
        180,
        exact(at(3, 9, 14)),
        (datetime(2027, 3, 9, 11, 0, tzinfo=UTC),),
        at(3, 10, 9),
    ),
    ("next_week", C1, 180, window(at(3, 8), at(3, 15)), (), at(3, 8, 9)),
    ("calendar_end", at(3, 19, 16), 0, ASAP, (), NO_AFTER),
    ("last_slot", at(3, 19, 15, 30), 60, ASAP, (), at(3, 19, 16)),
    ("beyond_calendar", C1, 180, day(at(4, 5)), (), NO_WINDOW),
]


def run(
    case: tuple[str, datetime, float, RequestedWindow, tuple[datetime, ...], Any],
    slots: Sequence[Slot],
) -> SlotChoice:
    _, recorded, dur, win, exclude, _ = case
    return choose_slot(win, slots, not_before(recorded, dur), exclude)


def assert_expected(choice: SlotChoice, expected: Any) -> None:
    if isinstance(expected, FollowUpReason):
        assert choice.start is None
        assert choice.reason is expected
    else:
        assert choice.reason is None
        assert choice.start is not None
        assert choice.start == expected
        assert choice.start.utcoffset() == timedelta(hours=3)


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_choose_slot(
    case: tuple[str, datetime, float, RequestedWindow, tuple[datetime, ...], Any],
) -> None:
    assert_expected(run(case, CAL), case[5])


def test_unsorted_and_duplicated_input() -> None:
    reversed_cal = tuple(reversed(CAL))
    shuffled = list(CAL)
    random.Random(5303).shuffle(shuffled)  # noqa: S311
    variants = [reversed_cal, tuple(shuffled), CAL + CAL, tuple(shuffled) + reversed_cal]
    for case in CASES:
        for slots in variants:
            assert_expected(run(case, slots), case[5])


def test_empty_and_all_taken() -> None:
    nb = not_before(C0, 180)
    taken = tuple(Slot(s.start, s.end, False) for s in CAL)
    for slots in ((), taken):
        choice = choose_slot(ASAP, slots, nb)
        assert choice == SlotChoice(None, NO_AFTER)
    assert choose_slot(day(at(3, 10)), taken, nb) == SlotChoice(None, NO_WINDOW)


def test_exclude_all_candidates() -> None:
    nb = not_before(C0, 180)
    exclude = {s.start for s in CAL if s.available}
    assert choose_slot(ASAP, CAL, nb, exclude) == SlotChoice(None, NO_AFTER)


def test_naive_inputs_rejected() -> None:
    naive = datetime(2027, 3, 5, 11, 13)
    with pytest.raises(ValueError):
        choose_slot(ASAP, CAL, naive)
    with pytest.raises(ValueError):
        choose_slot(ASAP, CAL, not_before(C1, 180), [naive])


def test_slot_validation() -> None:
    s = at(3, 9, 14)
    assert Slot(s, s + timedelta(hours=1), True).available is True
    with pytest.raises(ValueError):
        Slot(datetime(2027, 3, 9, 14), datetime(2027, 3, 9, 15), True)
    with pytest.raises(ValueError):
        Slot(s, datetime(2027, 3, 9, 16), True)
    with pytest.raises(ValueError):
        Slot(s, s, True)
    with pytest.raises(ValueError):
        Slot(s, s - timedelta(hours=1), True)


def _epoch_min(offset: int) -> datetime:
    return datetime(2027, 2, 28, tzinfo=ISTANBUL) + timedelta(minutes=offset)


SPAN = (date(2027, 3, 26) - date(2027, 2, 28)).days * 24 * 60
minutes = st.integers(min_value=0, max_value=SPAN)
windows = st.one_of(
    minutes.map(lambda m: exact(_epoch_min(m))),
    st.tuples(minutes, st.integers(min_value=1, max_value=7 * 24 * 60)).map(
        lambda t: window(_epoch_min(t[0]), _epoch_min(t[0] + t[1]))
    ),
    st.just(ASAP),
)
_STARTS = [s.start for s in CAL]


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    win=windows,
    nb_min=minutes,
    exclude=st.sets(st.sampled_from(_STARTS), max_size=120),
)
def test_choice_invariants(win: RequestedWindow, nb_min: int, exclude: set[datetime]) -> None:
    nb = _epoch_min(nb_min)

    def eligible(s: Slot) -> bool:
        if not s.available or s.start <= nb or s.start in exclude:
            return False
        if win.kind is RequestKind.EXACT:
            assert win.start is not None
            return s.start >= win.start
        if win.kind is RequestKind.WINDOW:
            assert win.start is not None and win.end is not None
            return win.start <= s.start < win.end
        return True

    choice = choose_slot(win, CAL, nb, exclude)
    assert (choice.start is None) == (choice.reason is not None)
    expected = [s.start for s in CAL if eligible(s)]
    if choice.start is None:
        assert not expected
        want = NO_WINDOW if win.kind is RequestKind.WINDOW else NO_AFTER
        assert choice.reason is want
    else:
        assert choice.start in {s.start for s in CAL if s.available}
        assert choice.start > nb
        assert choice.start not in exclude
        assert choice.start == min(expected)


def test_conflict_loop_terminates() -> None:
    nb = not_before(C0, 180)
    exclude: set[datetime] = set()
    chosen: list[datetime] = []
    for _ in range(MAX_BOOKABLE + 1):
        choice = choose_slot(ASAP, CAL, nb, exclude)
        if choice.start is None:
            assert choice.reason is NO_AFTER
            break
        assert choice.start not in exclude
        chosen.append(choice.start)
        exclude.add(choice.start)
    else:
        pytest.fail("loop did not terminate")
    assert len(chosen) <= MAX_BOOKABLE
    assert len(set(chosen)) == len(chosen)


def test_not_before() -> None:
    assert not_before(C1, 180) == datetime(2027, 3, 5, 11, 13, tzinfo=ISTANBUL)
    assert not_before(C1, 180).utcoffset() == timedelta(hours=3)
    assert not_before(C1, 0) == C1
    for bad in (-1, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            not_before(C1, bad)
    with pytest.raises(ValueError):
        not_before(datetime(2027, 3, 5, 11, 10), 180)


def test_slot_choice_validation() -> None:
    with pytest.raises(ValueError):
        SlotChoice(at(3, 9, 14), NO_AFTER)
    with pytest.raises(ValueError):
        SlotChoice(None, None)
    assert SlotChoice(at(3, 9, 14), None).reason is None
    assert SlotChoice(None, NO_WINDOW).start is None


def test_follow_up_reason_values() -> None:
    assert NO_WINDOW == "no_slot_in_window"
    assert NO_AFTER == "no_slot_after_request"


def test_choose_slot_is_pure() -> None:
    path = REPO_ROOT / "src" / "voxrelay" / "scheduling" / "choose_slot.py"
    tree = ast.parse(path.read_text())
    banned = {"psycopg", "httpx", "os", "socket", "logging"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not banned & {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] not in banned
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            assert name not in {"now", "today", "utcnow", "time"}
