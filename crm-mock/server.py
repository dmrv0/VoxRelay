"""VoxRelay CRM mock: a small, unreliable CRM for the pipeline (Python standard library only).

Endpoints
    GET  /health      {"status": "ok", "chaos": <bool>}
    GET  /slots       {"timezone": ..., "slots": [{"start", "end", "available"}]}
    GET  /bookings    {"bookings": [...]}      GET /complaints  {"complaints": [...]}
    POST /bookings    {call_id, slot_start, requested_start|null, note}  -> 201 | 409 | 422
    POST /complaints  {call_id, summary}                                  -> 201 | 422

Every POST needs an `Idempotency-Key`. The key is bound to the path and the parsed JSON body: the
same key and body replay the stored answer (`Idempotent-Replayed: true`), the same key with
another path or body is 422 `idempotency_key_reused_with_different_request`. Only 200, 201 and
409 answers are stored; a 422 or a chaos failure leaves the key free.

Chaos (`CHAOS=1`, `CHAOS_SEED=<int>` makes the dice repeatable) hits POSTs and `GET /slots`,
before the key is looked up, so nothing is stored for it: more than 2 requests per second
server-wide get 429 with `Retry-After: 1`; 15% answer 500; 10% sleep `CHAOS_SLOW_S` (8) seconds
and are then handled normally. 5% of successful writes are committed and then the connection is
dropped without a response. `GET /health`, `/bookings` and `/complaints` are never chaotic.

State (bookings, complaints, idempotency records) is written to `STATE_FILE` (default
`/data/state.json`) after every change, atomically. The calendar is `CALENDAR_FILE` (default
`calendar.json` next to this file; `make_calendar.py` writes one). Slots marked unavailable in it
are prebooked.
"""

import json
import os
import random
import signal
import socket
import socketserver
import threading
import time
import uuid
from collections import deque
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Final

Json = dict[str, Any]

RATE_LIMIT: Final = 2
RATE_WINDOW_S: Final = 1.0
P_SERVER_ERROR: Final = 0.15
P_SLOW: Final = 0.10
P_LOST: Final = 0.05
REUSED: Final = "idempotency_key_reused_with_different_request"
POST_PATHS: Final = ("/bookings", "/complaints")
STORED_STATUSES: Final = (200, 201, 409)
MAX_BODY_BYTES: Final = 1_000_000


class Chaos:
    """The dice and the rate limiter. Thread safe; seedable for repeatable runs."""

    def __init__(self, enabled: bool, seed: str | None, slow_s: float) -> None:
        self.enabled = enabled
        self.slow_s = slow_s
        self._rng = random.Random(seed)  # noqa: S311 - fault injection, not security
        self._lock = threading.Lock()
        self._stamps: deque[float] = deque()

    def verdict(self) -> str:
        """`ok`, `429`, `500` or `slow` for one chaos-affected request."""
        if not self.enabled:
            return "ok"
        with self._lock:
            now = time.monotonic()
            while self._stamps and now - self._stamps[0] >= RATE_WINDOW_S:
                self._stamps.popleft()
            if len(self._stamps) >= RATE_LIMIT:
                return "429"
            self._stamps.append(now)
            roll = self._rng.random()
        if roll < P_SERVER_ERROR:
            return "500"
        return "slow" if roll < P_SERVER_ERROR + P_SLOW else "ok"

    def lose_response(self) -> bool:
        """True for the 5% of successful writes whose answer is dropped."""
        if not self.enabled:
            return False
        with self._lock:
            return self._rng.random() < P_LOST


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _is_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _text_or_null(body: Json, field: str) -> bool:
    return field not in body or body[field] is None or isinstance(body[field], str)


class Crm:
    """Calendar, bookings, complaints and idempotency records; one lock, one state file."""

    def __init__(self, calendar: Json, state_file: Path) -> None:
        self.timezone = str(calendar.get("timezone", "UTC"))
        self.slots: list[Json] = list(calendar["slots"])
        self._by_instant = {datetime.fromisoformat(s["start"]): s["start"] for s in self.slots}
        self._prebooked = {s["start"] for s in self.slots if not s["available"]}
        self._state_file = state_file
        self.lock = threading.RLock()
        self.bookings: list[Json] = []
        self.complaints: list[Json] = []
        self.idempotency: dict[str, Json] = {}
        self._load()

    def _load(self) -> None:
        try:
            state = json.loads(self._state_file.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return
        self.bookings = list(state.get("bookings", []))
        self.complaints = list(state.get("complaints", []))
        self.idempotency = dict(state.get("idempotency", {}))

    def _save(self) -> None:
        """Atomic: write a sibling file, flush it to disk, then rename it over the state."""
        data = {
            "bookings": self.bookings,
            "complaints": self.complaints,
            "idempotency": self.idempotency,
        }
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_file.with_name(self._state_file.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(self._state_file)

    def slot_listing(self) -> Json:
        with self.lock:
            taken = self._prebooked | {b["slot_start"] for b in self.bookings}
            slots = [{**s, "available": s["start"] not in taken} for s in self.slots]
        return {"timezone": self.timezone, "slots": slots}

    def snapshot(self, kind: str) -> Json:
        with self.lock:
            return {kind: list(self.bookings if kind == "bookings" else self.complaints)}

    def post(self, path: str, key: str, body: Json) -> tuple[int, Json, bool, bool]:
        """Handle a POST: `(status, payload, replayed, created)`."""
        request = _canonical([path, body])
        with self.lock:
            seen = self.idempotency.get(key)
            if seen is not None:
                if seen["request"] != request:
                    return 422, {"error": REUSED}, False, False
                return seen["status"], seen["response"], True, False
            status, payload = self._book(body) if path == "/bookings" else self._complain(body)
            if status in STORED_STATUSES:
                self.idempotency[key] = {"request": request, "status": status, "response": payload}
                self._save()
        return status, payload, False, status == 201  # noqa: PLR2004 - HTTP 201 Created

    def _slot_error(self, body: Json) -> Json | None:
        fields_ok = _is_text(body.get("call_id")) and _is_text(body.get("slot_start"))
        if not (fields_ok and _text_or_null(body, "requested_start")):
            return {"error": "invalid_request"}
        if not _text_or_null(body, "note"):
            return {"error": "invalid_request"}
        try:
            start = datetime.fromisoformat(body["slot_start"])
        except ValueError:
            return {"error": "invalid_request"}
        if start.tzinfo is None:
            return {"error": "invalid_request"}
        return None if start in self._by_instant else {"error": "unknown_slot"}

    def _book(self, body: Json) -> tuple[int, Json]:
        error = self._slot_error(body)
        if error is not None:
            return 422, error
        start = self._by_instant[datetime.fromisoformat(body["slot_start"])]
        if start in self._prebooked or any(b["slot_start"] == start for b in self.bookings):
            return 409, {"error": "slot_taken"}
        booking = {
            "id": "bk_" + uuid.uuid4().hex[:10],
            "call_id": body["call_id"],
            "slot_start": start,
            "requested_start": body.get("requested_start"),
            "note": body.get("note"),
            "created_at": _now(),
        }
        self.bookings.append(booking)
        return 201, booking

    def _complain(self, body: Json) -> tuple[int, Json]:
        if not (_is_text(body.get("call_id")) and _is_text(body.get("summary"))):
            return 422, {"error": "invalid_request"}
        complaint = {
            "id": "cp_" + uuid.uuid4().hex[:10],
            "call_id": body["call_id"],
            "summary": body["summary"],
            "created_at": _now(),
        }
        self.complaints.append(complaint)
        return 201, complaint


class Handler(BaseHTTPRequestHandler):
    """One request. `crm` and `chaos` are set on the class by `make_server`."""

    protocol_version = "HTTP/1.1"
    server_version = "VoxRelayCRM/1"
    crm: Crm
    chaos: Chaos

    def log_message(self, format: str, *args: Any) -> None:
        """One line per request without the body (it may hold call text)."""
        if args and len(args) >= 2:  # noqa: PLR2004 - (request line, status, size)
            line = f"{self.command} {self.path.split('?')[0]} {args[1]}"
            os.write(2, (line + "\n").encode())

    def _reply(self, status: int, payload: Json, headers: dict[str, str] | None = None) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _drop(self) -> None:
        """Close the connection without a response (the write was already committed)."""
        self.close_connection = True
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.connection.close()

    def _chaos_gate(self) -> bool:
        """Apply chaos; True when the request was already answered (or must not go on)."""
        verdict = self.chaos.verdict()
        if verdict == "429":
            self._reply(429, {"error": "rate_limited"}, {"Retry-After": "1"})
        elif verdict == "500":
            self._reply(500, {"error": "internal_error"})
        elif verdict == "slow":
            time.sleep(self.chaos.slow_s)
        return verdict in {"429", "500"}

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if path == "/health":
            self._reply(200, {"status": "ok", "chaos": self.chaos.enabled})
        elif path in {"/bookings", "/complaints"}:
            self._reply(200, self.crm.snapshot(path[1:]))
        elif path == "/slots":
            if not self._chaos_gate():
                self._reply(200, self.crm.slot_listing())
        else:
            self._reply(404, {"error": "not_found"})

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        return self.rfile.read(min(max(length, 0), MAX_BODY_BYTES))

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        raw = self._read_body()
        if path not in POST_PATHS:
            self._reply(404, {"error": "not_found"})
            return
        if self._chaos_gate():
            return
        key = self.headers.get("Idempotency-Key")
        if not key:
            self._reply(400, {"error": "missing_idempotency_key"})
            return
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            body = None
        if not isinstance(body, dict):
            self._reply(400, {"error": "invalid_json"})
            return
        status, payload, replayed, created = self.crm.post(path, key, body)
        if created and self.chaos.lose_response():
            self._drop()
            return
        self._reply(status, payload, {"Idempotent-Replayed": "true"} if replayed else None)


class Server(ThreadingHTTPServer):
    """`ThreadingHTTPServer` without the reverse DNS lookup of its own address at start-up."""

    daemon_threads = True

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "crm-mock", self.server_address[1]


def make_server(port: int, crm: Crm, chaos: Chaos) -> Server:
    handler = type("BoundHandler", (Handler,), {"crm": crm, "chaos": chaos})
    return Server(("0.0.0.0", port), handler)  # noqa: S104 - in a container


def main() -> None:
    calendar_file = Path(os.environ.get("CALENDAR_FILE", Path(__file__).with_name("calendar.json")))
    calendar = json.loads(calendar_file.read_text(encoding="utf-8"))
    crm = Crm(calendar, Path(os.environ.get("STATE_FILE", "/data/state.json")))
    chaos = Chaos(
        os.environ.get("CHAOS", "0") == "1",
        os.environ.get("CHAOS_SEED") or None,
        float(os.environ.get("CHAOS_SLOW_S", "8")),
    )
    server = make_server(int(os.environ.get("PORT", "8080")), crm, chaos)
    stop = threading.Thread(target=server.shutdown)
    signal.signal(signal.SIGTERM, lambda _signum, _frame: stop.start())
    server.serve_forever()


if __name__ == "__main__":
    main()
