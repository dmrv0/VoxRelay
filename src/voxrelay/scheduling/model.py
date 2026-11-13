"""Value types for a requested meeting time (pure, no I/O)."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Final, Literal
from zoneinfo import ZoneInfo

ISTANBUL: Final = ZoneInfo("Europe/Istanbul")

_INVALID: Final = "invalid requested window"


class RequestKind(StrEnum):
    EXACT = "exact"
    WINDOW = "window"
    ASAP = "asap"


def _aware(value: datetime | None) -> bool:
    return value is None or value.utcoffset() is not None


@dataclass(frozen=True)
class RequestedWindow:
    """A requested time: `exact` has a start, `window` a start and an exclusive end, `asap` none."""

    kind: RequestKind
    start: datetime | None
    end: datetime | None

    def __post_init__(self) -> None:
        if not (_aware(self.start) and _aware(self.end)):
            raise ValueError(_INVALID)
        has_start = self.start is not None
        has_end = self.end is not None
        if (has_start, has_end) != _PRESENCE[self.kind]:
            raise ValueError(_INVALID)
        if self.start is not None and self.end is not None and self.end <= self.start:
            raise ValueError(_INVALID)


_PRESENCE: Final[dict[RequestKind, tuple[bool, bool]]] = {
    RequestKind.EXACT: (True, False),
    RequestKind.WINDOW: (True, True),
    RequestKind.ASAP: (False, False),
}


@dataclass(frozen=True)
class Unresolved:
    """The intent named a date that does not exist; the meeting needs a human."""

    reason: Literal["invalid_date"]
