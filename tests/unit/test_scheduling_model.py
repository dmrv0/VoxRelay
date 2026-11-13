"""Task 5.3 support: `RequestedWindow` invariants and `Unresolved` (types of Task 5.2)."""

from datetime import datetime, timedelta

import pytest

from voxrelay.scheduling.model import ISTANBUL, RequestedWindow, RequestKind, Unresolved

START = datetime(2027, 3, 9, 16, 0, tzinfo=ISTANBUL)
END = START + timedelta(hours=2)
NAIVE = datetime(2027, 3, 9, 16, 0)


def test_valid_windows() -> None:
    assert RequestedWindow(RequestKind.EXACT, START, None).end is None
    assert RequestedWindow(RequestKind.WINDOW, START, END).end == END
    assert RequestedWindow(RequestKind.ASAP, None, None).start is None


@pytest.mark.parametrize(
    ("kind", "start", "end"),
    [
        (RequestKind.EXACT, NAIVE, None),
        (RequestKind.WINDOW, START, NAIVE + timedelta(days=1)),
        (RequestKind.WINDOW, START, None),
        (RequestKind.WINDOW, START, START),
        (RequestKind.WINDOW, START, START - timedelta(hours=1)),
        (RequestKind.EXACT, START, END),
        (RequestKind.EXACT, None, None),
        (RequestKind.ASAP, START, None),
        (RequestKind.ASAP, None, END),
    ],
)
def test_invalid_windows(kind: RequestKind, start: datetime | None, end: datetime | None) -> None:
    with pytest.raises(ValueError, match="invalid requested window") as exc:
        RequestedWindow(kind, start, end)
    assert str(exc.value) == "invalid requested window"


def test_unresolved_and_kind_values() -> None:
    assert Unresolved("invalid_date").reason == "invalid_date"
    assert [k.value for k in RequestKind] == ["exact", "window", "asap"]
    assert str(ISTANBUL) == "Europe/Istanbul"
