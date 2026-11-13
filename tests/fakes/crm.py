"""Task 6.2: `FakeCrm`, an in-process CRM that behaves like `crm-mock/server.py` (fictional data).

`FakeCrm` is an `httpx.MockTransport` handler. It reproduces the mock's semantics, request by
request (a conformance test replays one request sequence against the real server and compares):

- every POST needs `Idempotency-Key` (400 `missing_idempotency_key`) and a JSON body (400
  `invalid_json`); a key is bound to path + parsed body; same key + same body replays the stored
  answer with `Idempotent-Replayed: true`, anything else under that key is 422
  `idempotency_key_reused_with_different_request`; only 200/201/409 are stored;
- bookings: 422 `invalid_request` (`call_id` and `slot_start` non-empty text, `slot_start` an ISO
  time with an offset, `requested_start` and `note` text or null), 422 `unknown_slot` (not in
  `crm-mock/calendar.json`), 409 `slot_taken` (prebooked or already booked), else 201 `bk_...`;
- complaints: 422 `invalid_request` (`call_id` and `summary` non-empty text), else 201 `cp_...`;
- `GET /slots` = the mock's calendar minus prebooked and booked slots; `GET /bookings`,
  `GET /complaints` list the stored records and are never chaotic; unknown paths are 404.

Chaos is a script, not dice. `fake.script("POST /bookings", "500", "timeout", "lost", None)`
consumes one item per request to that route: `"500"`, `"429"` (`Retry-After: 1`) and `"timeout"`
(`httpx.ReadTimeout`) happen before the key lookup, so nothing is stored, exactly like the mock's
`chaos_before`; `"connect"` (`httpx.ConnectError`, nothing sent) likewise; `"lost"` commits a fresh
201 and then raises `httpx.RemoteProtocolError` (a replay or a 409 is answered normally); `None`
means no fault. `stale(*starts)` makes `GET /slots` report booked slots as available;
`advertise(start, end)` adds a slot the CRM does not know (POST then answers `unknown_slot`).

Every request is recorded (method, path, key, raw body bytes, the client's timeout, the status).
Nothing here touches the network.
"""

import json
import threading
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final

import httpx

from tests.support import REPO_ROOT

if TYPE_CHECKING:
    from voxrelay.crm.client import CrmClient

CALENDAR_PATH: Final = REPO_ROOT / "crm-mock" / "calendar.json"
BASE_URL: Final = "http://crm.test"
REUSED: Final = "idempotency_key_reused_with_different_request"
POST_PATHS: Final = ("/bookings", "/complaints")
Fault = str | None
Json = dict[str, Any]


@dataclass
class Recorded:
    """One request the fake saw. `status` is `None` when the handler raised instead."""

    method: str
    path: str
    key: str | None
    body: bytes
    timeout: Mapping[str, float | None]
    status: int | None = None
    replayed: bool = False
    fault: Fault = None


@dataclass
class _Answer:
    status: int
    body: Json
    headers: dict[str, str] = field(default_factory=dict)
    fresh: bool = False


def _json_response(answer: _Answer) -> httpx.Response:
    data = json.dumps(answer.body, ensure_ascii=False).encode()
    headers = {"Content-Type": "application/json", **answer.headers}
    return httpx.Response(answer.status, content=data, headers=headers)


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _valid_booking(body: Json) -> bool:
    """The mock's field checks: text ids, an aware ISO `slot_start`, optional text-or-null rest."""
    if not (_is_text(body.get("call_id")) and _is_text(body.get("slot_start"))):
        return False
    if any(not isinstance(body.get(f, ""), str | None) for f in ("requested_start", "note")):
        return False
    try:
        return datetime.fromisoformat(body["slot_start"]).tzinfo is not None
    except ValueError:
        return False


class NoopLimiter:
    """A rate limiter that never waits; records how it was used (`acquires`, `penalties`)."""

    def __init__(self) -> None:
        self.acquires = 0
        self.penalties: list[float] = []

    def acquire(self) -> float:
        self.acquires += 1
        return 0.0

    def penalize(self, seconds: float) -> None:
        self.penalties.append(seconds)


def no_sleep(seconds: float) -> None:
    """A `sleep` that returns at once (retry delays must not slow a test down)."""


def zero_rand() -> float:
    """A jitter draw of 0: every in-client retry delay collapses to its `Retry-After` floor."""
    return 0.0


class FakeCrm:
    """The scripted CRM. Use `transport()` as the `httpx` transport of the client under test."""

    def __init__(self) -> None:
        calendar = json.loads(CALENDAR_PATH.read_text())
        self._timezone: str = calendar["timezone"]
        self._calendar: list[Json] = calendar["slots"]
        self._slot_starts = {
            datetime.fromisoformat(slot["start"]): slot["start"] for slot in self._calendar
        }
        self._prebooked = {slot["start"] for slot in self._calendar if not slot["available"]}
        self._lock = threading.RLock()
        self._idempotency: dict[str, Json] = {}
        self._bookings: list[Json] = []
        self._complaints: list[Json] = []
        self._requests: list[Recorded] = []
        self._scripts: dict[str, deque[Fault]] = defaultdict(deque)
        self._stale: set[str] = set()
        self._phantoms: list[Json] = []
        self.on_request: Callable[[str, str, bytes], None] | None = None

    # ---- set-up ------------------------------------------------------------------------
    def script(self, route: str, *faults: Fault) -> None:
        """Queue faults for `route` (`"POST /bookings"`, `"POST /complaints"`, `"GET /slots"`)."""
        with self._lock:
            self._scripts[route].extend(faults)

    def stale(self, *starts: str) -> None:
        """`GET /slots` reports these slots as available even when they are taken."""
        with self._lock:
            self._stale.update(starts)

    def advertise(self, start: str, end: str) -> None:
        """`GET /slots` lists a slot (available) that `POST /bookings` does not know."""
        with self._lock:
            self._phantoms.append({"start": start, "end": end, "available": True})

    def clear_advertised(self) -> None:
        with self._lock:
            self._phantoms.clear()

    def preoccupy(self, slot_start: str, call_id: str = "someone:else") -> None:
        """Another caller already booked `slot_start` (no idempotency entry, like a stranger)."""
        with self._lock:
            self._bookings.append(self._new_booking({"call_id": call_id, "slot_start": slot_start}))

    def preload(self, path: str, key: str, body: Json) -> Json:
        """POST as a stranger would, with no chaos and no recording; returns the stored record."""
        with self._lock:
            answer = self._post(path, key, json.dumps(body).encode())
        assert answer.status in {200, 201}, "preload must succeed"
        return answer.body

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    # ---- what the tests read ---------------------------------------------------------
    @property
    def requests(self) -> list[Recorded]:
        with self._lock:
            return list(self._requests)

    @property
    def bookings(self) -> list[Json]:
        with self._lock:
            return [dict(b) for b in self._bookings]

    @property
    def complaints(self) -> list[Json]:
        with self._lock:
            return [dict(c) for c in self._complaints]

    def count(self, method: str, path: str) -> int:
        return sum(1 for r in self.requests if (r.method, r.path) == (method, path))

    def posts(self, path: str | None = None) -> list[Recorded]:
        return [r for r in self.requests if r.method == "POST" and (path is None or r.path == path)]

    # ---- the handler -----------------------------------------------------------------
    def __call__(self, request: httpx.Request) -> httpx.Response:
        method, path, body = request.method, request.url.path, request.content
        recorded = Recorded(
            method,
            path,
            request.headers.get("Idempotency-Key"),
            body,
            dict(request.extensions.get("timeout", {})),
        )
        with self._lock:
            self._requests.append(recorded)
        if self.on_request is not None:
            self.on_request(method, path, body)
        return self._handle(request, recorded)

    def _handle(self, request: httpx.Request, recorded: Recorded) -> httpx.Response:
        method, path = recorded.method, recorded.path
        if method == "GET":
            return self._get(request, recorded)
        if method == "POST" and path in POST_PATHS:
            return self._post_request(request, recorded)
        return self._finish(recorded, _Answer(404, {"error": "not_found"}))

    def _finish(self, recorded: Recorded, answer: _Answer) -> httpx.Response:
        recorded.status = answer.status
        recorded.replayed = answer.headers.get("Idempotent-Replayed") == "true"
        return _json_response(answer)

    def _fault(self, request: httpx.Request, recorded: Recorded) -> httpx.Response | None:
        """The scripted failure for this chaos-affected request, or `None` (`lost` is later)."""
        with self._lock:
            queue = self._scripts[f"{recorded.method} {recorded.path}"]
            fault = queue.popleft() if queue else None
        recorded.fault = fault
        if fault == "500":
            return self._finish(recorded, _Answer(500, {"error": "internal_error"}))
        if fault == "429":
            return self._finish(
                recorded, _Answer(429, {"error": "rate_limited"}, {"Retry-After": "1"})
            )
        if fault == "timeout":
            raise httpx.ReadTimeout("fake read timeout", request=request)
        if fault == "connect":
            raise httpx.ConnectError("fake connect error", request=request)
        return None

    def _get(self, request: httpx.Request, recorded: Recorded) -> httpx.Response:
        path = recorded.path
        if path == "/slots":
            failed = self._fault(request, recorded)
            if failed is not None:
                return failed
        with self._lock:
            if path == "/health":
                return self._finish(recorded, _Answer(200, {"status": "ok", "chaos": True}))
            if path == "/slots":
                return self._finish(recorded, _Answer(200, self._slots()))
            if path == "/bookings":
                return self._finish(recorded, _Answer(200, {"bookings": list(self._bookings)}))
            if path == "/complaints":
                return self._finish(recorded, _Answer(200, {"complaints": list(self._complaints)}))
        return self._finish(recorded, _Answer(404, {"error": "not_found"}))

    def _slots(self) -> Json:
        taken = (self._prebooked | {b["slot_start"] for b in self._bookings}) - self._stale
        slots = [
            {"start": s["start"], "end": s["end"], "available": s["start"] not in taken}
            for s in self._calendar
        ]
        return {"timezone": self._timezone, "slots": [*slots, *self._phantoms]}

    def _post_request(self, request: httpx.Request, recorded: Recorded) -> httpx.Response:
        failed = self._fault(request, recorded)
        if failed is not None:
            return failed
        with self._lock:
            answer = self._post(recorded.path, recorded.key, recorded.body)
        if recorded.fault == "lost" and answer.fresh:
            raise httpx.RemoteProtocolError("fake connection dropped", request=request)
        return self._finish(recorded, answer)

    def _post(self, path: str, key: str | None, raw: bytes) -> _Answer:
        if not key:
            return _Answer(400, {"error": "missing_idempotency_key"})
        try:
            parsed = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            return _Answer(400, {"error": "invalid_json"})
        body: Json = parsed
        seen = self._idempotency.get(key)
        if seen:
            if seen["path"] != path or seen["request"] != body:
                return _Answer(422, {"error": REUSED})
            return _Answer(seen["status"], seen["response"], {"Idempotent-Replayed": "true"})
        answer = self._create_booking(body) if path == "/bookings" else self._create_complaint(body)
        if answer.status in (200, 201, 409):
            self._idempotency[key] = {
                "path": path,
                "request": body,
                "status": answer.status,
                "response": answer.body,
            }
        return answer

    @staticmethod
    def _now() -> str:
        return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _new_booking(self, body: Json) -> Json:
        return {
            "id": "bk_" + uuid.uuid4().hex[:10],
            "call_id": body.get("call_id"),
            "slot_start": body.get("slot_start"),
            "requested_start": body.get("requested_start"),
            "note": body.get("note"),
            "created_at": self._now(),
        }

    def _create_booking(self, body: Json) -> _Answer:
        if not _valid_booking(body):
            return _Answer(422, {"error": "invalid_request"})
        slot = self._slot_starts.get(datetime.fromisoformat(body["slot_start"]))
        if slot is None:
            return _Answer(422, {"error": "unknown_slot"})
        if slot in self._prebooked or any(b["slot_start"] == slot for b in self._bookings):
            return _Answer(409, {"error": "slot_taken"})
        booking = self._new_booking({**body, "slot_start": slot})
        self._bookings.append(booking)
        return _Answer(201, booking, fresh=True)

    def _create_complaint(self, body: Json) -> _Answer:
        if not (_is_text(body.get("call_id")) and _is_text(body.get("summary"))):
            return _Answer(422, {"error": "invalid_request"})
        complaint = {
            "id": "cp_" + uuid.uuid4().hex[:10],
            "call_id": body["call_id"],
            "summary": body["summary"],
            "created_at": self._now(),
        }
        self._complaints.append(complaint)
        return _Answer(201, complaint, fresh=True)


def make_client(
    fake: FakeCrm,
    limiter: NoopLimiter | None = None,
    *,
    max_sends: int = 3,
    sleep: Callable[[float], None] = no_sleep,
    rand: Callable[[], float] = zero_rand,
) -> "CrmClient":
    """A real `CrmClient` on `fake`'s transport: no limiter wait, no retry sleep, no jitter."""
    from voxrelay.crm.client import CrmClient  # noqa: PLC0415 - lazy: the fake works without 6.2

    return CrmClient(
        BASE_URL,
        limiter if limiter is not None else NoopLimiter(),
        transport=fake.transport(),
        max_sends=max_sends,
        sleep=sleep,
        rand=rand,
    )
