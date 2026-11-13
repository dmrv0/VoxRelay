"""The real `crm-mock/calendar.json`, read-only, parsed with `parse_slots` (Task 5.3)."""

import json
from typing import Any

from tests.support import REPO_ROOT
from voxrelay.scheduling.choose_slot import Slot, parse_slots

CALENDAR_PATH = REPO_ROOT / "crm-mock" / "calendar.json"


def raw_calendar() -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(CALENDAR_PATH.read_text())
    return payload


CAL: tuple[Slot, ...] = parse_slots(raw_calendar())
