"""The CRM HTTP client: stored bytes in, classified results out (Task 6.2).

Every send goes through the shared rate limiter first (`acquire`), then `on_send` (the caller's
lease check and `mark_sent`), then the wire. A `POST` sends the stored body bytes untouched with
its `Idempotency-Key`; a retry inside one call resends the same bytes under the same key, so a
response lost after the CRM committed replays instead of duplicating.

Per request, up to `max_sends` sends (jittered backoff floored at `Retry-After` in between):

- 200/201 -> `SUCCESS` with the record (it must carry a string `id`, else `crm_bad_response`),
  409 -> `CONFLICT`, 422 `idempotency_key_reused_with_different_request` -> `KEY_MISMATCH`, any
  other status that is not retried -> `REJECTED` (the caller raises `http_<status>`);
- 429 (the limiter is penalised by `Retry-After`), 408 and 5xx are retried, then raised as
  `RateLimitedError` / `TransientError`; transport failures likewise, except that on a `POST` a
  read or write timeout or a lost connection raises `AmbiguousError` (the write may have landed).

The CRM's `error` field is read only to compare it with one constant; neither it nor any other
body text is logged, stored or put in an exception message. `GET /bookings` and `GET /complaints`
are unthrottled (the mock does not count them) and serve reconciliation by exact `call_id`.
"""

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Final, Protocol

import httpx

from voxrelay.httpx_errors import status_step_error, transport_step_error
from voxrelay.queue.errors import (
    PermanentError,
    RateLimitedError,
    StepError,
    backoff_s,
    default_rand,
)
from voxrelay.scheduling.choose_slot import Slot, parse_slots

DEFAULT_TIMEOUT_S: Final = 15.0
DEFAULT_MAX_SENDS: Final = 3
RETRY_BASE_S: Final = 0.5
RETRY_CAP_S: Final = 4.0
KEY_REUSED_ERROR: Final = "idempotency_key_reused_with_different_request"
BAD_RESPONSE: Final = "crm_bad_response"
DUPLICATE_CALL_ID: Final = "crm_duplicate_call_id"

_HTTP_OK: Final = 200
_HTTP_CREATED: Final = 201
_HTTP_CONFLICT: Final = 409
_HTTP_UNPROCESSABLE: Final = 422
_HTTP_REQUEST_TIMEOUT: Final = 408
_HTTP_TOO_MANY_REQUESTS: Final = 429
_FIRST_SERVER_ERROR: Final = 500
_LAST_SERVER_ERROR: Final = 599
_BAD_RESPONSE_MESSAGE: Final = "unexpected crm response"

OnSend = Callable[[], None]


class CrmLimiter(Protocol):
    """The shared limiter: wait for a request slot (`acquire`), push the queue back (`penalize`)."""

    def acquire(self) -> float: ...

    def penalize(self, seconds: float) -> None: ...


class PostOutcome(StrEnum):
    SUCCESS = "success"
    CONFLICT = "conflict"
    KEY_MISMATCH = "key_mismatch"
    REJECTED = "rejected"


@dataclass(frozen=True)
class PostResult:
    """A definitive answer to a `POST`: `record` is the CRM's record on `SUCCESS`, else `None`."""

    outcome: PostOutcome
    status: int
    record: Mapping[str, Any] | None


def classify_post(status: int, error_code: str | None) -> PostOutcome:
    """The outcome of a definitive `POST` answer (`error_code`: the body's `error`, if any)."""
    if status in (_HTTP_OK, _HTTP_CREATED):
        return PostOutcome.SUCCESS
    if status == _HTTP_CONFLICT:
        return PostOutcome.CONFLICT
    if status == _HTTP_UNPROCESSABLE and error_code == KEY_REUSED_ERROR:
        return PostOutcome.KEY_MISMATCH
    return PostOutcome.REJECTED


def _is_retryable(status: int) -> bool:
    return (
        status in (_HTTP_REQUEST_TIMEOUT, _HTTP_TOO_MANY_REQUESTS)
        or _FIRST_SERVER_ERROR <= status <= _LAST_SERVER_ERROR
    )


def _json_or_none(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _error_code(response: httpx.Response) -> str | None:
    """The body's `error` string, for comparison only (never logged or stored)."""
    body = _json_or_none(response)
    code = body.get("error") if isinstance(body, Mapping) else None
    return code if isinstance(code, str) else None


def _bad_response() -> PermanentError:
    return PermanentError(BAD_RESPONSE, _BAD_RESPONSE_MESSAGE)


def _record(response: httpx.Response) -> Mapping[str, Any]:
    body = _json_or_none(response)
    if not isinstance(body, Mapping) or not isinstance(body.get("id"), str):
        raise _bad_response()
    return body


def _require_ok(response: httpx.Response) -> None:
    """A read that did not answer 200 is permanent (retryable statuses never get this far)."""
    if response.status_code != _HTTP_OK:
        raise PermanentError(f"http_{response.status_code}", f"http status={response.status_code}")


def _list_of_records(response: httpx.Response, field: str) -> list[Mapping[str, Any]]:
    _require_ok(response)
    body = _json_or_none(response)
    records = body.get(field) if isinstance(body, Mapping) else None
    if not isinstance(records, list) or not all(isinstance(r, Mapping) for r in records):
        raise _bad_response()
    return records


class CrmClient:
    """Synchronous CRM client; one `httpx.Client` (connection pool), closed by `close()`."""

    def __init__(  # noqa: PLR0913 - the seams (transport, timing, jitter) are keyword-only
        self,
        base_url: str,
        limiter: CrmLimiter,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_sends: int = DEFAULT_MAX_SENDS,
        sleep: Callable[[float], None] = time.sleep,
        rand: Callable[[], float] = default_rand,
    ) -> None:
        if max_sends < 1:
            raise ValueError("max_sends must be at least 1")
        self._limiter = limiter
        self._max_sends = max_sends
        self._sleep = sleep
        self._rand = rand
        self._http = httpx.Client(
            base_url=base_url, timeout=timeout_s, transport=transport, trust_env=False
        )

    def close(self) -> None:
        """Release the connection pool; safe to call twice."""
        self._http.close()

    # ---- writes -------------------------------------------------------------------------
    def post(
        self, path: str, key: str, body: bytes, *, on_send: OnSend | None = None
    ) -> PostResult:
        """`POST` the stored `body` bytes under `key`; `on_send` runs before every send."""
        headers = {"Idempotency-Key": key, "Content-Type": "application/json"}
        response = self._send(
            "POST", path, headers=headers, content=body, throttled=True, on_send=on_send
        )
        outcome = classify_post(response.status_code, _error_code(response))
        record = _record(response) if outcome is PostOutcome.SUCCESS else None
        return PostResult(outcome, response.status_code, record)

    # ---- reads --------------------------------------------------------------------------
    def get_slots(self) -> tuple[Slot, ...]:
        """`GET /slots` (throttled, chaos-affected, maybe stale); a malformed list is permanent."""
        response = self._send("GET", "/slots", throttled=True)
        _require_ok(response)
        try:
            return parse_slots(_json_or_none(response))
        except ValueError:
            raise _bad_response() from None

    def find_booking(self, call: str) -> Mapping[str, Any] | None:
        """The one booking whose `call_id` is exactly `call`, else `None` (unthrottled read)."""
        return self._find("/bookings", "bookings", call)

    def find_complaint(self, call: str) -> Mapping[str, Any] | None:
        """The one complaint whose `call_id` is exactly `call`, else `None` (unthrottled read)."""
        return self._find("/complaints", "complaints", call)

    def _find(self, path: str, field: str, call: str) -> Mapping[str, Any] | None:
        response = self._send("GET", path, throttled=False)
        matches = [r for r in _list_of_records(response, field) if r.get("call_id") == call]
        if len(matches) > 1:
            raise PermanentError(DUPLICATE_CALL_ID, "more than one crm record for the call")
        return matches[0] if matches else None

    # ---- the send loop ------------------------------------------------------------------
    def _send(  # noqa: PLR0913 - one request's shape, keyword-only
        self,
        method: str,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        content: bytes | None = None,
        throttled: bool,
        on_send: OnSend | None = None,
    ) -> httpx.Response:
        """Send up to `max_sends` times; return the first answer that is not retryable."""
        is_write = method == "POST"
        sent = 0
        while True:
            sent += 1
            if throttled:
                self._limiter.acquire()
            if on_send is not None:
                on_send()
            answer = self._attempt(method, path, headers, content, is_write=is_write)
            if isinstance(answer, httpx.Response):
                return answer
            if sent >= self._max_sends:
                raise answer
            self._sleep(self._delay(sent - 1, answer))

    def _attempt(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str] | None,
        content: bytes | None,
        *,
        is_write: bool,
    ) -> httpx.Response | StepError:
        """One send: the response if final, else the classified error to retry or raise."""
        try:
            response = self._http.request(method, path, headers=headers, content=content)
        except httpx.TransportError as exc:
            error = transport_step_error(exc, is_write=is_write)
            if error is None:  # not a network event we model: a bug in our request
                raise
            return error
        if not _is_retryable(response.status_code):
            return response
        error = status_step_error(response, datetime.now(UTC))
        if isinstance(error, RateLimitedError) and error.error.retry_after_s is not None:
            self._limiter.penalize(error.error.retry_after_s)
        return error

    def _delay(self, n: int, error: StepError) -> float:
        """Jittered `min(4, 0.5 * 2**n)` seconds, never below the CRM's `Retry-After`."""
        floor = error.error.retry_after_s or 0.0
        return max(floor, backoff_s(n, self._rand, base_s=RETRY_BASE_S, cap_s=RETRY_CAP_S))
