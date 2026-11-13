"""Write a calendar for the CRM mock: weekday hourly slots, some of them prebooked.

    python crm-mock/make_calendar.py [--first 2027-03-01] [--last 2027-03-19] \
        [--prebook 2027-03-05T13:00 ...] [--out crm-mock/calendar.json]

Slots start on the hour from `--from-hour` (default 9) to `--to-hour` (default 16), Monday to
Friday, Europe/Istanbul (+03:00, no daylight saving time). `--prebook` takes local slot starts and
marks them unavailable. Without `--prebook` the six defaults below are used (`--prebook none`
gives an empty calendar of bookings). Point the mock at another file with `CALENDAR_FILE`.
"""

import argparse
import json
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final

ISTANBUL: Final = timezone(timedelta(hours=3))
ZONE_NAME: Final = "Europe/Istanbul"
SATURDAY: Final = 5
DEFAULT_PREBOOKED: Final = (
    "2027-03-05T13:00",
    "2027-03-08T12:00",
    "2027-03-08T13:00",
    "2027-03-09T15:00",
    "2027-03-09T16:00",
    "2027-03-11T09:00",
)


def build_calendar(
    first: date, last: date, prebooked: Sequence[str], from_hour: int = 9, to_hour: int = 16
) -> dict[str, Any]:
    """The calendar document: every weekday in `first..last`, hourly starts `from_hour..to_hour`."""
    taken = {datetime.fromisoformat(p).replace(tzinfo=ISTANBUL) for p in prebooked}
    slots: list[dict[str, Any]] = []
    day = first
    while day <= last:
        if day.weekday() < SATURDAY:
            for hour in range(from_hour, to_hour + 1):
                start = datetime(day.year, day.month, day.day, hour, tzinfo=ISTANBUL)
                slots.append(
                    {
                        "start": start.isoformat(timespec="seconds"),
                        "end": (start + timedelta(hours=1)).isoformat(timespec="seconds"),
                        "available": start not in taken,
                    }
                )
        day += timedelta(days=1)
    return {"timezone": ZONE_NAME, "slots": slots}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument("--first", type=date.fromisoformat, default=date(2027, 3, 1))
    parser.add_argument("--last", type=date.fromisoformat, default=date(2027, 3, 19))
    parser.add_argument("--from-hour", type=int, default=9)
    parser.add_argument("--to-hour", type=int, default=16)
    parser.add_argument("--prebook", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("calendar.json"))
    args = parser.parse_args()
    prebooked = (
        DEFAULT_PREBOOKED if args.prebook is None else [p for p in args.prebook if p != "none"]
    )
    calendar = build_calendar(args.first, args.last, prebooked, args.from_hour, args.to_hour)
    args.out.write_text(json.dumps(calendar, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
