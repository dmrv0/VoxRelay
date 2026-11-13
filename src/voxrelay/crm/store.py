"""The CRM outbox on Postgres: what `crm.sync` reads and records (Task 6.2).

Every method is one short tenant transaction (`StepContext.tx()`), never open across an HTTP call
or a limiter sleep. Every write starts with `require_lease`: it locks the job row and aborts with
`LeaseLost` when another worker owns the job, so a stale worker changes nothing. `request_json`,
the key and the slot are immutable for `voxrelay_app` by column grant; a body is only read back.

`insert_action` is the outbox write: it commits before any POST. A second insert for a key the
tenant already has is the same request by construction (the key hashes who/what/slot): an
identical stored body is reused (a `failed_permanent` row is revived to `pending`: same key and
same body replay exactly once), a different one is `crm_key_mismatch`. Nothing here logs.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Final, Protocol
from uuid import UUID

from psycopg import Connection
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from voxrelay.queue.claim import require_lease
from voxrelay.queue.errors import PermanentError
from voxrelay.scheduling.model import RequestedWindow, RequestKind

if TYPE_CHECKING:  # a runtime import would be circular: `voxrelay.steps` imports the CRM step
    from voxrelay.steps.base import StepContext


@dataclass(frozen=True)
class Action:
    """One outbox row: the frozen request of a booking or a complaint."""

    id: UUID
    kind: str  # "booking" | "complaint"
    slot_start: datetime | None
    idempotency_key: str
    request_json: bytes
    status: str


@dataclass(frozen=True)
class ComplaintState:
    status: str  # "pending" | "created"
    summary: str


@dataclass(frozen=True)
class MeetingState:
    status: str  # "pending" | "booked" | "needs_follow_up"
    window: RequestedWindow | None
    note: str | None
    tried_slots: tuple[datetime, ...]


@dataclass(frozen=True)
class SyncInput:
    """Everything `sync` needs, read in one transaction; `actions` are the live rows only."""

    tenant_id: str
    external_id: str
    recorded_at: datetime
    duration_s: float
    has_complaint: bool
    has_meeting: bool
    complaint: ComplaintState | None
    meeting: MeetingState | None
    actions: tuple[Action, ...]


class CrmStore(Protocol):
    """The port `crm.sync` talks to (Postgres in production, an in-memory fake in tests)."""

    def load(self) -> SyncInput: ...

    def insert_action(
        self, kind: str, slot_start: datetime | None, idempotency_key: str, request_json: bytes
    ) -> Action: ...

    def mark_sent(self, action: Action) -> None: ...

    def record_success(
        self, action: Action, http_status: int, record: Mapping[str, Any]
    ) -> None: ...

    def record_conflict(self, action: Action) -> None: ...

    def record_rejected(self, action: Action, status: int) -> None: ...

    def adopt_complaint(self, crm_id: str) -> None: ...

    def adopt_booking(self, slot_start: datetime, crm_id: str) -> None: ...

    def follow_up(self, reason: str) -> None: ...


_LOAD_CALL: Final = """
SELECT r.external_id, r.recorded_at, t.duration_s, e.has_meeting, e.has_complaint
  FROM recordings AS r
  JOIN extractions AS e ON e.tenant_id = r.tenant_id AND e.recording_id = r.id
  JOIN transcripts AS t ON t.tenant_id = r.tenant_id AND t.recording_id = r.id
 WHERE r.tenant_id = %s AND r.id = %s
"""
_LOAD_COMPLAINT: Final = (
    "SELECT status, summary FROM complaints WHERE tenant_id = %s AND recording_id = %s"
)
_LOAD_MEETING: Final = """
SELECT status, requested_kind, requested_start, requested_end, note, tried_slots
  FROM meetings WHERE tenant_id = %s AND recording_id = %s
"""
_LOAD_ACTIONS: Final = """
SELECT id, kind, slot_start, idempotency_key, request_json, status
  FROM crm_actions
 WHERE tenant_id = %s AND recording_id = %s AND status IN ('pending', 'in_flight')
 ORDER BY created_at, id
"""
_INSERT_ACTION: Final = """
INSERT INTO crm_actions (tenant_id, recording_id, kind, slot_start, idempotency_key, request_json)
VALUES (%s, %s, %s, %s, %s, %s)
ON CONFLICT (tenant_id, idempotency_key) DO NOTHING
RETURNING id, kind, slot_start, idempotency_key, request_json, status
"""
_SELECT_BY_KEY: Final = """
SELECT id, kind, slot_start, idempotency_key, request_json, status
  FROM crm_actions WHERE tenant_id = %s AND idempotency_key = %s
"""
_REVIVE_ACTION: Final = """
UPDATE crm_actions SET status = 'pending', http_status = NULL, response = NULL, updated_at = now()
 WHERE tenant_id = %s AND id = %s AND status = 'failed_permanent'
"""
_MARK_SENT: Final = """
UPDATE crm_actions SET status = 'in_flight', attempts = attempts + 1, updated_at = now()
 WHERE tenant_id = %s AND id = %s AND status IN ('pending', 'in_flight')
"""
_ACTION_DONE: Final = """
UPDATE crm_actions SET status = %s, http_status = %s, response = %s, updated_at = now()
 WHERE tenant_id = %s AND id = %s
"""
_COMPLAINT_CREATED: Final = """
UPDATE complaints SET status = 'created', crm_complaint_id = %s, updated_at = now()
 WHERE tenant_id = %s AND recording_id = %s
"""
_MEETING_BOOKED: Final = """
UPDATE meetings SET status = 'booked', booked_slot_start = %s, crm_booking_id = %s,
                    updated_at = now()
 WHERE tenant_id = %s AND recording_id = %s
"""
_MEETING_TRIED: Final = """
UPDATE meetings
   SET tried_slots = CASE WHEN %(slot)s = ANY(tried_slots) THEN tried_slots
                          ELSE array_append(tried_slots, %(slot)s) END,
       updated_at = now()
 WHERE tenant_id = %(tenant)s AND recording_id = %(recording)s
"""
_MEETING_FOLLOW_UP: Final = """
UPDATE meetings SET status = 'needs_follow_up', follow_up_reason = %s, updated_at = now()
 WHERE tenant_id = %s AND recording_id = %s
"""


def _action(row: TupleRow) -> Action:
    return Action(
        id=row[0],
        kind=row[1],
        slot_start=row[2],
        idempotency_key=row[3],
        request_json=row[4].encode("utf-8"),
        status=row[5],
    )


def _window(row: TupleRow) -> RequestedWindow | None:
    """The request of a meeting row (`None` for one that could not be resolved)."""
    if row[1] is None:
        return None
    return RequestedWindow(RequestKind(row[1]), row[2], row[3])


class PostgresCrmStore:
    """`CrmStore` for the job a `StepContext` leases (its tenant, recording and lease)."""

    def __init__(self, ctx: "StepContext") -> None:
        self._ctx = ctx
        self._tenant = ctx.lease.tenant_id
        self._recording = ctx.lease.recording_id

    def _key(self) -> tuple[str, UUID]:
        return (self._tenant, self._recording)

    def load(self) -> SyncInput:
        """Call data, outcome rows and live actions; `extraction_missing` without an extraction."""
        with self._ctx.tx() as tx:
            call = tx.execute(_LOAD_CALL, self._key()).fetchone()
            complaint = tx.execute(_LOAD_COMPLAINT, self._key()).fetchone()
            meeting = tx.execute(_LOAD_MEETING, self._key()).fetchone()
            actions = tx.execute(_LOAD_ACTIONS, self._key()).fetchall()
        if call is None:
            raise PermanentError("extraction_missing", "no extraction for this recording")
        return SyncInput(
            tenant_id=self._tenant,
            external_id=call[0],
            recorded_at=call[1],
            duration_s=float(call[2]),
            has_complaint=call[4],
            has_meeting=call[3],
            complaint=None if complaint is None else ComplaintState(complaint[0], complaint[1]),
            meeting=None if meeting is None else self._meeting(meeting),
            actions=tuple(_action(row) for row in actions),
        )

    @staticmethod
    def _meeting(row: TupleRow) -> MeetingState:
        return MeetingState(row[0], _window(row), row[4], tuple(row[5]))

    @contextmanager
    def _fenced(self) -> Iterator[Connection[TupleRow]]:
        """A tenant transaction that starts by fencing on the lease (and locks the job row)."""
        with self._ctx.tx() as tx:
            require_lease(tx, self._ctx.lease)
            yield tx

    def insert_action(
        self, kind: str, slot_start: datetime | None, idempotency_key: str, request_json: bytes
    ) -> Action:
        """Commit the frozen request before its first POST (reuse an identical one by key)."""
        body = request_json.decode("utf-8")
        params = (self._tenant, self._recording, kind, slot_start, idempotency_key, body)
        with self._fenced() as tx:
            inserted = tx.execute(_INSERT_ACTION, params).fetchone()
            if inserted is not None:
                return _action(inserted)
            row = tx.execute(_SELECT_BY_KEY, (self._tenant, idempotency_key)).fetchone()
            if row is None or row[4] != body:
                raise PermanentError("crm_key_mismatch", "stored request differs for this key")
            action = _action(row)
            if action.status != "failed_permanent":
                return action
            tx.execute(_REVIVE_ACTION, (self._tenant, action.id))
            return replace(action, status="pending")

    def mark_sent(self, action: Action) -> None:
        """`in_flight`, one more attempt: called once before every send."""
        with self._fenced() as tx:
            tx.execute(_MARK_SENT, (self._tenant, action.id))

    def record_success(self, action: Action, http_status: int, record: Mapping[str, Any]) -> None:
        """The CRM created (or replayed) the record: action and outcome row in one transaction."""
        crm_id = str(record["id"])
        with self._fenced() as tx:
            args = ("succeeded", http_status, Jsonb({"id": crm_id}), self._tenant, action.id)
            tx.execute(_ACTION_DONE, args)
            if action.kind == "complaint":
                tx.execute(_COMPLAINT_CREATED, (crm_id, self._tenant, self._recording))
            else:
                booked = (action.slot_start, crm_id, self._tenant, self._recording)
                tx.execute(_MEETING_BOOKED, booked)

    def record_conflict(self, action: Action) -> None:
        """409: the slot is taken; remember it so the next choice skips it."""
        with self._fenced() as tx:
            tx.execute(_ACTION_DONE, ("conflict", 409, None, self._tenant, action.id))
            tx.execute(
                _MEETING_TRIED,
                {"slot": action.slot_start, "tenant": self._tenant, "recording": self._recording},
            )

    def record_rejected(self, action: Action, status: int) -> None:
        """A permanent refusal (4xx or key mismatch): the action is dead."""
        with self._fenced() as tx:
            tx.execute(_ACTION_DONE, ("failed_permanent", status, None, self._tenant, action.id))

    def adopt_complaint(self, crm_id: str) -> None:
        """The CRM already holds this call's complaint: store its id, send nothing."""
        with self._fenced() as tx:
            tx.execute(_COMPLAINT_CREATED, (crm_id, self._tenant, self._recording))

    def adopt_booking(self, slot_start: datetime, crm_id: str) -> None:
        """The CRM already holds this call's booking: store its slot and id, send nothing."""
        with self._fenced() as tx:
            tx.execute(_MEETING_BOOKED, (slot_start, crm_id, self._tenant, self._recording))

    def follow_up(self, reason: str) -> None:
        """No usable slot: the meeting needs a human."""
        with self._fenced() as tx:
            tx.execute(_MEETING_FOLLOW_UP, (reason, self._tenant, self._recording))
