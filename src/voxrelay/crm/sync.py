"""The exactly-once CRM algorithm (PLAN section 7), over two ports: the outbox store and the client.

`sync` creates the recording's complaint, then its booking, each at most once:

- a live outbox action (`pending` / `in_flight`) is resent unchanged (stored bytes, same key);
- with none, the CRM is asked by exact `call_id` first (`GET /complaints|/bookings`, unthrottled):
  a record already there is adopted, nothing is sent (state loss, a stale worker's write);
- otherwise the body and key are built, committed to the outbox (`insert_action`) and only then
  posted. The booking slot comes from `choose_slot` over one `GET /slots` per attempt; a `409` is
  the arbiter: the slot goes to `tried_slots` and the next one is chosen from the same list;
- `KEY_MISMATCH` (the CRM holds this key for another body) records the action as failed and adopts
  the CRM's record for the call. With nothing to adopt a complaint ends as `crm_key_mismatch`; a
  booking is treated as a conflict (that slot goes to `tried_slots`, the next one is chosen);
  `REJECTED` ends as `http_<n>`.

Before every send the lease is checked and the send is recorded (`on_send`), so a worker that lost
its job sends nothing and an ambiguous send is resent from the same row. No store call overlaps an
HTTP call. Logs carry event names, `tenant_id`, `external_id`, `step` and an `error_code` only:
never a body, summary, note, key or CRM id. The caller's `context` (`recording_id`, `attempt`)
is added to every line.
"""

from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Any, Final, cast

from voxrelay.crm.body import booking_body, call_id, complaint_body, idempotency_key
from voxrelay.crm.client import CrmClient, PostOutcome, PostResult
from voxrelay.crm.store import Action, CrmStore, SyncInput
from voxrelay.logging import get_logger
from voxrelay.queue.errors import PermanentError
from voxrelay.scheduling.choose_slot import (
    FollowUpReason,
    Slot,
    choose_slot,
    format_slot_start,
    not_before,
)
from voxrelay.scheduling.model import RequestedWindow

COMPLAINT: Final = "complaint"
BOOKING: Final = "booking"
_PATHS: Final = {COMPLAINT: "/complaints", BOOKING: "/bookings"}
_STEP: Final = "crm_sync"
_NO_CONTEXT: Final[Mapping[str, str | int]] = MappingProxyType({})

log = get_logger(__name__)


class _Run:
    """One `sync` call: the ports, the loaded input, and the slot list fetched at most once."""

    def __init__(
        self,
        store: CrmStore,
        crm: CrmClient,
        check_lease: Callable[[], None],
        data: SyncInput,
        context: Mapping[str, str | int],
    ) -> None:
        self.store = store
        self.crm = crm
        self.check_lease = check_lease
        self.data = data
        self.context = context
        self.call = call_id(data.tenant_id, data.external_id)
        self._slots: tuple[Slot, ...] | None = None

    def slots(self) -> tuple[Slot, ...]:
        if self._slots is None:
            self._slots = self.crm.get_slots()
        return self._slots

    def live(self, kind: str) -> Action | None:
        return next((a for a in self.data.actions if a.kind == kind), None)

    def log(self, event: str, error_code: str | None = None) -> None:
        extra: dict[str, str | int] = {
            **self.context,
            "tenant_id": self.data.tenant_id,
            "external_id": self.data.external_id,
            "step": _STEP,
        }
        if error_code is not None:
            extra["error_code"] = error_code
        log.info(event, extra=extra)


def sync(
    store: CrmStore,
    crm: CrmClient,
    check_lease: Callable[[], None],
    *,
    context: Mapping[str, str | int] = _NO_CONTEXT,
) -> None:
    """Create this recording's complaint and booking in the CRM, each at most once.

    `context` (allow-listed log fields: `recording_id`, `attempt`) rides on every log line.
    """
    run = _Run(store, crm, check_lease, store.load(), context)
    _complaint(run)
    _booking(run)


def _crm_id(record: Mapping[str, Any]) -> str:
    crm_id = record.get("id")
    if not isinstance(crm_id, str):
        raise PermanentError("crm_bad_response", "unexpected crm response")
    return crm_id


def _slot_of(record: Mapping[str, Any]) -> datetime:
    """The slot of a CRM booking record; anything but an aware ISO time is a bad response."""
    text = record.get("slot_start")
    try:
        slot = datetime.fromisoformat(text) if isinstance(text, str) else None
    except ValueError:
        slot = None
    if slot is None or slot.utcoffset() is None:
        raise PermanentError("crm_bad_response", "unexpected crm response")
    return slot


def _adopt(run: _Run, kind: str) -> bool:
    """Adopt the CRM's record for this call, if it has one (no request is sent)."""
    if kind == COMPLAINT:
        found = run.crm.find_complaint(run.call)
        if found is not None:
            run.store.adopt_complaint(_crm_id(found))
    else:
        found = run.crm.find_booking(run.call)
        if found is not None:
            run.store.adopt_booking(_slot_of(found), _crm_id(found))
    if found is not None:
        run.log(f"crm.{kind}_adopted")
    return found is not None


# ---- sending one action ---------------------------------------------------------------------
def _post(run: _Run, action: Action) -> PostOutcome:
    """Send the stored request and record the definitive answer; errors propagate unrecorded."""

    def on_send() -> None:
        run.check_lease()
        run.store.mark_sent(action)

    path = _PATHS[action.kind]
    result = run.crm.post(path, action.idempotency_key, action.request_json, on_send=on_send)
    if result.outcome is PostOutcome.SUCCESS:
        run.store.record_success(action, result.status, cast("Mapping[str, Any]", result.record))
        run.log(f"crm.{action.kind}_created")
    elif result.outcome is PostOutcome.CONFLICT and action.kind == BOOKING:
        run.store.record_conflict(action)
        run.log("crm.booking_conflict")
    elif result.outcome is PostOutcome.KEY_MISMATCH:
        return _key_mismatch(run, action, result)
    else:
        _rejected(run, action, result)
    return result.outcome


def _key_mismatch(run: _Run, action: Action, result: PostResult) -> PostOutcome:
    """Adopt the CRM's record; else a booking is a conflict (next slot), a complaint ends."""
    run.store.record_rejected(action, result.status)
    if _adopt(run, action.kind):
        return result.outcome
    run.log("crm.key_mismatch", "crm_key_mismatch")
    if action.kind == BOOKING:
        run.store.record_conflict(action)
        return PostOutcome.CONFLICT
    raise PermanentError("crm_key_mismatch", "crm holds this key for another request")


def _rejected(run: _Run, action: Action, result: PostResult) -> None:
    run.store.record_rejected(action, result.status)
    code = f"http_{result.status}"
    run.log("crm.rejected", code)
    raise PermanentError(code, f"http status={result.status}")


# ---- complaint ------------------------------------------------------------------------------
def _complaint(run: _Run) -> None:
    data = run.data
    if not data.has_complaint:
        return
    state = data.complaint
    if state is None:
        raise PermanentError("complaint_missing", "extraction has a complaint but no row")
    if state.status == "created":
        return
    action = run.live(COMPLAINT)
    if action is None:
        if _adopt(run, COMPLAINT):
            return
        key = idempotency_key(data.tenant_id, data.external_id, COMPLAINT, None)
        action = run.store.insert_action(
            COMPLAINT, None, key, complaint_body(run.call, state.summary)
        )
    _post(run, action)


# ---- booking --------------------------------------------------------------------------------
def _booking(run: _Run) -> None:
    meeting = run.data.meeting
    if not run.data.has_meeting or meeting is None or meeting.status != "pending":
        return
    if meeting.window is None or meeting.note is None:
        raise PermanentError("meeting_incomplete", "pending meeting has no request or note")
    action = run.live(BOOKING)
    if action is None and _adopt(run, BOOKING):
        return
    excluded = list(meeting.tried_slots)
    tries = 0
    while True:
        if action is None:
            action = _new_booking(run, meeting.window, meeting.note, excluded)
            if action is None:
                return
        if _post(run, action) is not PostOutcome.CONFLICT:
            return
        excluded.append(cast("datetime", action.slot_start))
        action = None
        tries += 1
        if tries >= len(run.slots()):
            raise PermanentError("slot_loop_exhausted", "no slot left to try")


def _new_booking(
    run: _Run, window: RequestedWindow, note: str, excluded: list[datetime]
) -> Action | None:
    """Choose the next slot and commit its request; `None` after storing a follow-up reason."""
    data = run.data
    choice = choose_slot(
        window, run.slots(), not_before(data.recorded_at, data.duration_s), excluded
    )
    start = choice.start
    if start is None:
        reason = cast("FollowUpReason", choice.reason)
        run.store.follow_up(reason.value)
        run.log("crm.follow_up", reason.value)
        return None
    key = idempotency_key(data.tenant_id, data.external_id, BOOKING, format_slot_start(start))
    body = booking_body(run.call, start, window.start, note)
    return run.store.insert_action(BOOKING, start, key, body)
