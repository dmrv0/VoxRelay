"""Task 6.2: an in-memory `CrmStore` for the unit tests of `voxrelay.crm.sync` (synthetic data).

INTERFACE PINNED BY THE TESTS (the brief names the methods, not the value types):

- `voxrelay.crm.store` defines frozen dataclasses (keyword construction):
  `Action(id, kind, slot_start, idempotency_key, request_json: bytes, status)`;
  `ComplaintState(status, summary)`; `MeetingState(status, window: RequestedWindow | None, note,
  tried_slots: tuple[datetime, ...])`; `SyncInput(tenant_id, external_id, recorded_at, duration_s,
  has_complaint, has_meeting, complaint, meeting, actions: tuple[Action, ...])`.
  `actions` holds the live (`pending` / `in_flight`) rows only.
- the store port `sync()` calls, all without arguments the tests do not list here:
  `load()`, `insert_action(kind, slot_start, idempotency_key, request_json)`, `mark_sent(action)`,
  `record_success(action, http_status, record)`, `record_conflict(action)`,
  `record_rejected(action, status)`, `adopt_complaint(crm_id)`, `adopt_booking(slot_start, crm_id)`,
  `follow_up(reason)`.

`FakeStore.events` is the ordered log of calls, shared with the CRM fake's request log when a test
wants one timeline (`FakeStore.log`).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from voxrelay.crm.store import Action, ComplaintState, MeetingState, SyncInput
from voxrelay.scheduling.model import RequestedWindow, RequestKind

TENANT = "demo"
EXTERNAL_ID = "call_001"
CALL_ID = f"{TENANT}:{EXTERNAL_ID}"
RECORDED_AT = datetime.fromisoformat("2027-03-05T11:10:00+03:00")
SUMMARY = "Customer was billed twice and asks for a refund."
NOTE = "Requested 2027-03-10 10:00 (Europe/Istanbul)"
EXACT_0310_10 = RequestedWindow(
    RequestKind.EXACT, datetime.fromisoformat("2027-03-10T10:00:00+03:00"), None
)
ASAP = RequestedWindow(RequestKind.ASAP, None, None)


def window_of(start: str, end: str) -> RequestedWindow:
    return RequestedWindow(
        RequestKind.WINDOW, datetime.fromisoformat(start), datetime.fromisoformat(end)
    )


def sync_input(  # noqa: PLR0913 - one keyword per thing a test varies
    *,
    complaint: ComplaintState | None = None,
    meeting: MeetingState | None = None,
    has_complaint: bool | None = None,
    has_meeting: bool | None = None,
    actions: tuple[Action, ...] = (),
    duration_s: float = 0.0,
    recorded_at: datetime = RECORDED_AT,
) -> SyncInput:
    return SyncInput(
        tenant_id=TENANT,
        external_id=EXTERNAL_ID,
        recorded_at=recorded_at,
        duration_s=duration_s,
        has_complaint=complaint is not None if has_complaint is None else has_complaint,
        has_meeting=meeting is not None if has_meeting is None else has_meeting,
        complaint=complaint,
        meeting=meeting,
        actions=actions,
    )


def pending_complaint(summary: str = SUMMARY) -> ComplaintState:
    return ComplaintState(status="pending", summary=summary)


def pending_meeting(
    window: RequestedWindow = EXACT_0310_10,
    note: str = NOTE,
    tried: tuple[datetime, ...] = (),
) -> MeetingState:
    return MeetingState(status="pending", window=window, note=note, tried_slots=tried)


def live_action(
    kind: str,
    key: str,
    body: bytes,
    slot_start: datetime | None = None,
    status: str = "in_flight",
) -> Action:
    return Action(
        id=uuid4(),
        kind=kind,
        slot_start=slot_start,
        idempotency_key=key,
        request_json=body,
        status=status,
    )


@dataclass(frozen=True)
class Event:
    name: str
    args: tuple[Any, ...]


class FakeStore:
    """Records every port call; `insert_action` hands back a live `Action`."""

    def __init__(self, data: SyncInput, log: Callable[[str], None] | None = None) -> None:
        self.data = data
        self.events: list[Event] = []
        self._log = log
        self.actions: dict[UUID, Action] = {}

    def _note(self, name: str, *args: Any) -> None:
        self.events.append(Event(name, args))
        if self._log is not None:
            self._log(name)

    def names(self) -> list[str]:
        return [event.name for event in self.events]

    def calls(self, name: str) -> list[tuple[Any, ...]]:
        return [event.args for event in self.events if event.name == name]

    def load(self) -> SyncInput:
        self._note("load")
        return self.data

    def insert_action(
        self, kind: str, slot_start: datetime | None, idempotency_key: str, request_json: bytes
    ) -> Action:
        self._note("insert_action", kind, slot_start, idempotency_key, request_json)
        action = Action(
            id=uuid4(),
            kind=kind,
            slot_start=slot_start,
            idempotency_key=idempotency_key,
            request_json=request_json,
            status="pending",
        )
        self.actions[action.id] = action
        return action

    def mark_sent(self, action: Action) -> None:
        self._note("mark_sent", action)

    def record_success(self, action: Action, http_status: int, record: Mapping[str, Any]) -> None:
        self._note("record_success", action, http_status, dict(record))

    def record_conflict(self, action: Action) -> None:
        self._note("record_conflict", action)
        meeting = self.data.meeting
        if meeting is not None and action.slot_start is not None:
            tried = (*meeting.tried_slots, action.slot_start)
            self.data = replace(self.data, meeting=replace(meeting, tried_slots=tried))

    def record_rejected(self, action: Action, status: int) -> None:
        self._note("record_rejected", action, status)

    def adopt_complaint(self, crm_id: str) -> None:
        self._note("adopt_complaint", crm_id)

    def adopt_booking(self, slot_start: datetime, crm_id: str) -> None:
        self._note("adopt_booking", slot_start, crm_id)

    def follow_up(self, reason: str) -> None:
        self._note("follow_up", reason)
