"""Task 6.2: `CrmClient` over `FakeCrm` / scripted transports (no network, no real waits)."""

import json
from collections.abc import Callable
from typing import Any, Final

import httpx
import pytest

from tests.fakes.crm import BASE_URL, REUSED, FakeCrm, NoopLimiter, make_client, no_sleep, zero_rand
from voxrelay.crm.client import CrmClient, PostOutcome, PostResult, classify_post
from voxrelay.queue.errors import AmbiguousError, PermanentError, RateLimitedError, TransientError

KEY: Final = "vxr-" + "a" * 32
SLOT: Final = "2027-03-10T10:00:00+03:00"
MARKER: Final = "SENTETIKMARKERQX"
RAW_COMPLAINT: Final = '{"summary":"ı ş billed twice","call_id":"demo:call_001"}'.encode()
BOOKING: Final = json.dumps(
    {"call_id": "demo:call_001", "slot_start": SLOT, "requested_start": None, "note": "n"}
).encode()
SENDS: Final = 3
THREE_POSTS: Final = 3
SLOT_COUNT: Final = 120
READ_TIMEOUT_S: Final = 15.0
RETRY_AFTER_S: Final = 1.0
MAX_DELAY_S: Final = 4.0
CREATED: Final = 201
UNPROCESSABLE: Final = 422
BAD_REQUEST: Final = 400
Handler = Callable[[httpx.Request], httpx.Response]


def _client(
    handler: Handler, limiter: NoopLimiter | None = None, **kwargs: Any
) -> tuple[CrmClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    client = CrmClient(
        BASE_URL,
        limiter or NoopLimiter(),
        transport=httpx.MockTransport(record),
        sleep=kwargs.pop("sleep", no_sleep),
        rand=kwargs.pop("rand", zero_rand),
        **kwargs,
    )
    return client, seen


def _raising(exc_type: type[httpx.TransportError]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_type("synthetic", request=request)

    return handler


def _reply(status: int, body: Any = None) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=json.dumps(body or {}).encode())

    return handler


@pytest.mark.parametrize(
    ("status", "code", "expected", "rejected"),
    [
        (200, None, PostOutcome.SUCCESS, False),
        (201, None, PostOutcome.SUCCESS, False),
        (409, "slot_taken", PostOutcome.CONFLICT, False),
        (409, None, PostOutcome.CONFLICT, False),
        (422, REUSED, PostOutcome.KEY_MISMATCH, False),
        (422, "unknown_slot", PostOutcome.REJECTED, True),
        (422, None, PostOutcome.REJECTED, True),
        (400, "invalid_json", PostOutcome.REJECTED, True),
        (400, REUSED, PostOutcome.REJECTED, True),  # only a 422 is a key mismatch
        (404, "not_found", PostOutcome.REJECTED, True),
        (403, None, PostOutcome.REJECTED, True),
    ],
)
def test_classify_post_table(
    status: int, code: str | None, expected: PostOutcome, rejected: bool
) -> None:
    assert classify_post(status, code) is expected
    assert (expected is PostOutcome.REJECTED) is rejected


def test_post_sends_stored_bytes_and_key() -> None:
    fake = FakeCrm()
    client = make_client(fake)

    result = client.post("/complaints", KEY, RAW_COMPLAINT)

    (sent,) = fake.requests
    assert (sent.method, sent.path, sent.key) == ("POST", "/complaints", KEY)
    assert sent.body == RAW_COMPLAINT  # the stored bytes: never re-serialised or re-ordered
    assert isinstance(result, PostResult)
    assert (result.outcome, result.status) == (PostOutcome.SUCCESS, CREATED)
    assert result.record is not None
    assert result.record["id"].startswith("cp_")
    client.close()


def test_post_headers_and_base_url() -> None:
    client, seen = _client(_reply(CREATED, {"id": "cp_1"}))

    client.post("/complaints", KEY, RAW_COMPLAINT)

    (request,) = seen
    assert str(request.url) == f"{BASE_URL}/complaints"
    assert request.headers["Idempotency-Key"] == KEY
    assert request.headers["Content-Type"].startswith("application/json")
    client.close()


def test_a_replay_is_a_success_with_the_same_record() -> None:
    fake = FakeCrm()
    client = make_client(fake)

    first = client.post("/bookings", KEY, BOOKING)
    again = client.post("/bookings", KEY, BOOKING)

    assert (first.outcome, again.outcome) == (PostOutcome.SUCCESS, PostOutcome.SUCCESS)
    assert first.record == again.record
    assert fake.requests[1].replayed
    assert len(fake.bookings) == 1
    client.close()


def test_conflict_key_mismatch_and_rejection_are_results_not_errors() -> None:
    fake = FakeCrm()
    client = make_client(fake)
    fake.preoccupy(SLOT)
    taken = client.post("/bookings", KEY, BOOKING)
    other = json.dumps({"call_id": "x", "slot_start": SLOT, "note": "different"}).encode()
    reused = client.post("/bookings", KEY, other)
    unknown = json.dumps({"call_id": "x", "slot_start": "2027-03-10T10:30:00+03:00"}).encode()
    rejected = client.post("/bookings", "vxr-" + "b" * 32, unknown)

    assert (taken.outcome, taken.status, taken.record) == (PostOutcome.CONFLICT, 409, None)
    assert (reused.outcome, reused.status) == (PostOutcome.KEY_MISMATCH, UNPROCESSABLE)
    assert (rejected.outcome, rejected.status) == (PostOutcome.REJECTED, UNPROCESSABLE)
    assert len(fake.requests) == THREE_POSTS  # none of them was retried
    client.close()


def test_each_send_acquires_limiter() -> None:
    fake = FakeCrm()
    fake.script("POST /complaints", "500", "500", None)
    limiter = NoopLimiter()
    client = make_client(fake, limiter)

    result = client.post("/complaints", KEY, RAW_COMPLAINT)

    assert result.outcome is PostOutcome.SUCCESS
    assert len(fake.posts()) == SENDS
    assert limiter.acquires == SENDS
    client.close()


def test_get_slots_is_throttled_but_find_endpoints_are_not() -> None:
    fake = FakeCrm()
    limiter = NoopLimiter()
    client = make_client(fake, limiter)

    slots = client.get_slots()
    assert limiter.acquires == 1
    assert client.find_booking("demo:call_001") is None
    assert client.find_complaint("demo:call_001") is None

    assert limiter.acquires == 1  # GET /bookings and /complaints are not rate-counted by the mock
    assert len(slots) == SLOT_COUNT
    assert sum(1 for s in slots if s.available) == SLOT_COUNT - 6
    client.close()


def test_429_penalizes_by_retry_after() -> None:
    fake = FakeCrm()
    fake.script("POST /complaints", "429", None)
    limiter = NoopLimiter()
    client = make_client(fake, limiter)

    result = client.post("/complaints", KEY, RAW_COMPLAINT)

    assert limiter.penalties == [RETRY_AFTER_S]
    assert result.outcome is PostOutcome.SUCCESS
    client.close()


def test_retries_exhausted_429_raises_rate_limited() -> None:
    fake = FakeCrm()
    fake.script("POST /complaints", "429", "429", "429")
    limiter = NoopLimiter()
    client = make_client(fake, limiter)

    with pytest.raises(RateLimitedError) as excinfo:
        client.post("/complaints", KEY, RAW_COMPLAINT)

    assert (excinfo.value.error.code, excinfo.value.error.retry_after_s) == ("http_429", 1.0)
    assert limiter.penalties == [RETRY_AFTER_S] * SENDS
    assert len(fake.posts()) == SENDS
    assert fake.bookings == fake.complaints == []
    client.close()


def test_retries_exhausted_500_raises_transient() -> None:
    fake = FakeCrm()
    fake.script("POST /bookings", "500", "500", "500", None)
    client = make_client(fake)

    with pytest.raises(TransientError) as excinfo:
        client.post("/bookings", KEY, BOOKING)

    assert excinfo.value.error.code == "http_500"
    assert len(fake.posts()) == SENDS  # the fourth scripted answer was never asked for
    client.close()


@pytest.mark.parametrize(
    ("exc_type", "error_type", "code"),
    [
        (httpx.ReadTimeout, AmbiguousError, "read_timeout"),
        (httpx.WriteTimeout, AmbiguousError, "write_timeout"),
        (httpx.RemoteProtocolError, AmbiguousError, "connection_lost"),
        (httpx.ReadError, AmbiguousError, "connection_lost"),
        (httpx.ConnectError, TransientError, "connect_error"),
        (httpx.ConnectTimeout, TransientError, "connect_timeout"),
    ],
)
def test_retries_exhausted_transport_errors_raise_by_class(
    exc_type: type[httpx.TransportError], error_type: type[Exception], code: str
) -> None:
    client, seen = _client(_raising(exc_type))

    with pytest.raises(error_type) as excinfo:
        client.post("/bookings", KEY, BOOKING)

    assert excinfo.value.error.code == code  # type: ignore[attr-defined]
    assert len(seen) == SENDS
    assert {r.content for r in seen} == {BOOKING}  # every send carries the same bytes
    assert {r.headers["Idempotency-Key"] for r in seen} == {KEY}
    client.close()


def test_lost_response_is_resent_inside_the_client_and_replays() -> None:
    fake = FakeCrm()
    fake.script("POST /bookings", "lost")
    client = make_client(fake)

    result = client.post("/bookings", KEY, BOOKING)

    assert result.outcome is PostOutcome.SUCCESS
    assert fake.requests[1].replayed
    assert len(fake.bookings) == 1
    client.close()


def test_a_protocol_error_we_do_not_model_propagates_unchanged() -> None:
    client, _ = _client(lambda request: (_ for _ in ()).throw(httpx.LocalProtocolError("x")))

    with pytest.raises(httpx.LocalProtocolError):
        client.post("/bookings", KEY, BOOKING)
    client.close()


def test_retry_sleeps_are_floored_at_retry_after_and_jittered() -> None:
    fake = FakeCrm()
    fake.script("POST /complaints", "429", "429", "429")
    sleeps: list[float] = []
    client = make_client(fake, sleep=sleeps.append, rand=zero_rand)

    with pytest.raises(RateLimitedError):
        client.post("/complaints", KEY, RAW_COMPLAINT)

    assert len(sleeps) == SENDS - 1  # between sends only, never after the last one
    assert all(s >= RETRY_AFTER_S for s in sleeps)
    client.close()


def test_retry_sleeps_follow_the_jitter_and_stay_bounded() -> None:
    fake = FakeCrm()
    fake.script("POST /complaints", "500", "500", "500")
    full: list[float] = []
    none: list[float] = []
    for rand, out in ((lambda: 1.0, full), (zero_rand, none)):
        client = make_client(fake, sleep=out.append, rand=rand)
        with pytest.raises(TransientError):
            client.post("/complaints", KEY, RAW_COMPLAINT)
        fake.script("POST /complaints", "500", "500", "500")
        client.close()

    assert len(full) == len(none) == SENDS - 1
    assert all(0 < s <= MAX_DELAY_S for s in full)
    assert all(s == 0 for s in none)


def test_get_slots_retries_then_succeeds() -> None:
    fake = FakeCrm()
    fake.script("GET /slots", "500", "429", None)
    client = make_client(fake)

    assert len(client.get_slots()) == SLOT_COUNT
    assert fake.count("GET", "/slots") == SENDS
    client.close()


def test_get_slots_timeout_is_transient() -> None:
    client, seen = _client(_raising(httpx.ReadTimeout))

    with pytest.raises(TransientError) as excinfo:
        client.get_slots()

    assert excinfo.value.error.code == "read_timeout"  # a read is never ambiguous
    assert 1 <= len(seen) <= SENDS
    client.close()


def test_find_endpoints_match_call_id_exactly() -> None:
    fake = FakeCrm()
    fake.preload("/complaints", KEY, {"call_id": "demo:call_0011", "summary": "s"})
    fake.preload("/complaints", "vxr-" + "c" * 32, {"call_id": "demo:call_001", "summary": "t"})
    fake.preload("/bookings", "vxr-" + "d" * 32, {"call_id": "demo:call_001", "slot_start": SLOT})
    client = make_client(fake)

    complaint = client.find_complaint("demo:call_001")
    booking = client.find_booking("demo:call_001")

    assert complaint is not None
    assert (complaint["call_id"], complaint["summary"]) == ("demo:call_001", "t")
    assert booking is not None
    assert (booking["call_id"], booking["slot_start"]) == ("demo:call_001", SLOT)
    assert client.find_booking("demo:call_9") is None
    client.close()


@pytest.mark.parametrize("kind", ["booking", "complaint"])
def test_find_more_than_one_match_is_permanent(kind: str) -> None:
    fake = FakeCrm()
    if kind == "booking":
        fake.preoccupy(SLOT, "demo:call_001")
        fake.preoccupy("2027-03-10T11:00:00+03:00", "demo:call_001")
    else:
        for index, summary in enumerate(("a", "b")):
            body = {"call_id": "demo:call_001", "summary": summary}
            fake.preload("/complaints", f"vxr-{index}" * 8, body)
    client = make_client(fake)
    find = client.find_booking if kind == "booking" else client.find_complaint

    with pytest.raises(PermanentError) as excinfo:
        find("demo:call_001")

    assert excinfo.value.error.code == "crm_duplicate_call_id"
    client.close()


def test_find_failures_are_classified_as_reads() -> None:
    timeout, _ = _client(_raising(httpx.ReadTimeout))
    broken, _ = _client(_reply(500))

    with pytest.raises(TransientError) as slow:
        timeout.find_booking("c")
    with pytest.raises(TransientError) as down:
        broken.find_complaint("c")

    assert slow.value.error.code == "read_timeout"
    assert down.value.error.code == "http_500"
    timeout.close()
    broken.close()


def test_timeout_is_15s() -> None:
    client, seen = _client(_reply(CREATED, {"id": "cp_1"}))

    client.post("/complaints", KEY, RAW_COMPLAINT)

    assert seen[0].extensions["timeout"]["read"] == READ_TIMEOUT_S
    client.close()


@pytest.mark.parametrize("body", [{"call_id": "c"}, {"id": 5}, {"id": None}, [], "text"])
def test_2xx_without_id_permanent(body: Any) -> None:
    client, _ = _client(_reply(CREATED, body))

    with pytest.raises(PermanentError) as excinfo:
        client.post("/complaints", KEY, RAW_COMPLAINT)

    assert excinfo.value.error.code == "crm_bad_response"
    client.close()


def test_2xx_that_is_not_json_is_permanent() -> None:
    client, _ = _client(lambda request: httpx.Response(CREATED, content=b"<html>"))

    with pytest.raises(PermanentError) as excinfo:
        client.post("/complaints", KEY, RAW_COMPLAINT)

    assert excinfo.value.error.code == "crm_bad_response"
    client.close()


def test_provider_text_never_reaches_an_error() -> None:
    client, _ = _client(_reply(500, {"error": MARKER}))

    with pytest.raises(TransientError) as excinfo:
        client.post("/complaints", KEY, RAW_COMPLAINT)

    error = excinfo.value
    assert MARKER not in f"{error!s}{error.args}{error.error.message}{error.error.code}"
    client.close()


def test_close_is_idempotent() -> None:
    client = make_client(FakeCrm())

    client.close()
    client.close()
