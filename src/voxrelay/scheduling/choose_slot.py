"""Deterministic booking-slot choice from the CRM's slot list (pure, no I/O, no clock).

Rules (PLAN section 8): candidates are available slots that start after `not_before` and are not
in `exclude`. `exact t` takes the earliest candidate starting at or after `t`, `window [s, e)` the
earliest with `s <= start < e`, `asap` the earliest candidate. No candidate gives a follow-up
reason instead of a slot.
"""

import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any, Final

from voxrelay.scheduling.model import ISTANBUL, RequestedWindow, RequestKind

_INVALID_SLOT: Final = "invalid slot"
_INVALID_PAYLOAD: Final = "invalid slots payload"
_NAIVE: Final = "datetime must be timezone-aware"
_INVALID_CHOICE: Final = "exactly one of start and reason must be set"
_INVALID_DURATION: Final = "duration must be a finite, non-negative number of seconds"


def _is_aware(value: datetime) -> bool:
    return value.utcoffset() is not None


@dataclass(frozen=True)
class Slot:
    start: datetime
    end: datetime
    available: bool

    def __post_init__(self) -> None:
        if not (_is_aware(self.start) and _is_aware(self.end)) or self.end <= self.start:
            raise ValueError(_INVALID_SLOT)


class FollowUpReason(StrEnum):
    NO_SLOT_IN_WINDOW = "no_slot_in_window"
    NO_SLOT_AFTER_REQUEST = "no_slot_after_request"


@dataclass(frozen=True)
class SlotChoice:
    start: datetime | None
    reason: FollowUpReason | None

    def __post_init__(self) -> None:
        if (self.start is None) == (self.reason is None):
            raise ValueError(_INVALID_CHOICE)


def not_before(recorded_at: datetime, duration_s: float) -> datetime:
    """The call's end (Q7: no buffer); a slot must start strictly after it."""
    if not _is_aware(recorded_at):
        raise ValueError(_NAIVE)
    if not math.isfinite(duration_s) or duration_s < 0:
        raise ValueError(_INVALID_DURATION)
    return (recorded_at + timedelta(seconds=duration_s)).astimezone(ISTANBUL)


def _in_request(window: RequestedWindow, start: datetime) -> bool:
    lower = window.start
    if lower is None:  # asap
        return True
    if window.end is None:  # exact: that time or any later one
        return start >= lower
    return lower <= start < window.end


def choose_slot(
    window: RequestedWindow,
    slots: Sequence[Slot],
    not_before: datetime,
    exclude: Collection[datetime] = (),
) -> SlotChoice:
    """The earliest slot satisfying the request, or the reason there is none."""
    if not _is_aware(not_before):
        raise ValueError(_NAIVE)
    if not all(_is_aware(t) for t in exclude):
        raise ValueError(_NAIVE)
    tried = set(exclude)
    candidates = sorted(
        s.start for s in slots if s.available and s.start > not_before and s.start not in tried
    )
    for start in candidates:
        if _in_request(window, start):
            return SlotChoice(start.astimezone(ISTANBUL), None)
    if window.kind is RequestKind.WINDOW:
        return SlotChoice(None, FollowUpReason.NO_SLOT_IN_WINDOW)
    return SlotChoice(None, FollowUpReason.NO_SLOT_AFTER_REQUEST)


def _typed[T](entry: Mapping[str, Any], key: str, kind: type[T]) -> T:
    value = entry.get(key)
    if not isinstance(value, kind):
        raise ValueError(_INVALID_PAYLOAD)
    return value


def _parse_slot(entry: object) -> Slot:
    if not isinstance(entry, Mapping):
        raise ValueError(_INVALID_PAYLOAD)
    return Slot(
        datetime.fromisoformat(_typed(entry, "start", str)),
        datetime.fromisoformat(_typed(entry, "end", str)),
        _typed(entry, "available", bool),
    )


def parse_slots(payload: Mapping[str, Any]) -> tuple[Slot, ...]:
    """Parse a `GET /slots` body; any malformed entry raises a value-free `ValueError`."""
    if not isinstance(payload, Mapping):
        raise ValueError(_INVALID_PAYLOAD)
    raw = payload.get("slots")
    if not isinstance(raw, list):
        raise ValueError(_INVALID_PAYLOAD)
    try:
        return tuple(_parse_slot(entry) for entry in raw)
    except ValueError:
        raise ValueError(_INVALID_PAYLOAD) from None


def format_slot_start(start: datetime) -> str:
    """The exact string the CRM compares, e.g. `2027-03-09T15:00:00+03:00`."""
    return start.astimezone(ISTANBUL).isoformat(timespec="seconds")
