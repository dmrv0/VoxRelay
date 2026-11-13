"""Task 6.2: `FakeCrm` itself, against the semantics of `crm-mock/server.py`."""

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from tests.fakes.crm import BASE_URL, REUSED, FakeCrm

SLOT = "2027-03-10T10:00:00+03:00"
PREBOOKED = "2027-03-05T13:00:00+03:00"
BOOKING = {"call_id": "demo:call_001", "slot_start": SLOT, "requested_start": None, "note": "n"}
COMPLAINT = {"call_id": "demo:call_001", "summary": "Customer was billed twice."}
KEY = "vxr-" + "a" * 32
OK = 200
CREATED = 201
SLOT_COUNT = 120
PREBOOKED_COUNT = 6
CONFLICT = 409
NOT_FOUND = 404
SERVER_ERROR = 500
READ_TIMEOUT_S = 15.0
Json = dict[str, Any]


@pytest.fixture
def fake() -> FakeCrm:
    return FakeCrm()


@pytest.fixture
def http(fake: FakeCrm) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=BASE_URL, transport=fake.transport()) as client:
        yield client


def _post(http: httpx.Client, path: str, key: str | None, body: Any) -> httpx.Response:
    headers = {"Idempotency-Key": key} if key else {}
    return http.post(path, headers=headers, content=json.dumps(body).encode())


def test_calendar_is_the_mocks(http: httpx.Client) -> None:
    slots = http.get("/slots").json()["slots"]

    assert len(slots) == SLOT_COUNT
    assert sum(1 for s in slots if not s["available"]) == PREBOOKED_COUNT
    assert {"start": PREBOOKED, "end": "2027-03-05T14:00:00+03:00", "available": False} in slots


def test_post_requires_key_and_json(http: httpx.Client) -> None:
    missing = _post(http, "/bookings", None, BOOKING)
    invalid = http.post("/bookings", headers={"Idempotency-Key": KEY}, content=b"{nope")

    assert (missing.status_code, missing.json()) == (400, {"error": "missing_idempotency_key"})
    assert (invalid.status_code, invalid.json()) == (400, {"error": "invalid_json"})


def test_booking_created_then_replayed(http: httpx.Client, fake: FakeCrm) -> None:
    first = _post(http, "/bookings", KEY, BOOKING)
    again = _post(http, "/bookings", KEY, BOOKING)

    assert (first.status_code, again.status_code) == (CREATED, CREATED)
    assert "Idempotent-Replayed" not in first.headers
    assert again.headers["Idempotent-Replayed"] == "true"
    assert first.json() == again.json()
    assert first.json()["id"].startswith("bk_")
    assert len(fake.bookings) == 1


def test_same_key_other_body_or_path_is_422(http: httpx.Client) -> None:
    _post(http, "/bookings", KEY, BOOKING)

    other_body = _post(http, "/bookings", KEY, {**BOOKING, "note": "changed"})
    other_path = _post(http, "/complaints", KEY, COMPLAINT)

    assert [other_body.status_code, other_path.status_code] == [422, 422]
    assert other_body.json() == other_path.json() == {"error": REUSED}


def test_body_key_order_does_not_matter_but_values_do(http: httpx.Client) -> None:
    _post(http, "/complaints", KEY, COMPLAINT)

    reordered = _post(http, "/complaints", KEY, dict(reversed(COMPLAINT.items())))

    assert reordered.status_code == CREATED  # compared as parsed JSON, like the mock
    assert reordered.headers["Idempotent-Replayed"] == "true"


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ({"slot_start": SLOT}, "invalid_request"),
        ({"call_id": "c"}, "invalid_request"),
        ({"call_id": "c", "slot_start": "2027-03-10T10:30:00+03:00"}, "unknown_slot"),
    ],
)
def test_booking_validation_is_422_and_not_stored(
    http: httpx.Client, fake: FakeCrm, body: Json, error: str
) -> None:
    first = _post(http, "/bookings", KEY, body)
    second = _post(http, "/bookings", KEY, BOOKING)  # 422 was not stored: the key is still free

    assert (first.status_code, first.json()) == (422, {"error": error})
    assert second.status_code == CREATED
    assert len(fake.bookings) == 1


def test_complaint_validation_and_creation(http: httpx.Client, fake: FakeCrm) -> None:
    bad = _post(http, "/complaints", KEY, {"call_id": "c"})
    good = _post(http, "/complaints", KEY, COMPLAINT)

    assert (bad.status_code, bad.json()) == (422, {"error": "invalid_request"})
    assert good.status_code == CREATED
    assert good.json()["id"].startswith("cp_")
    assert fake.complaints[0]["summary"] == COMPLAINT["summary"]


def test_taken_and_prebooked_slots_are_409_and_the_409_is_stored(
    http: httpx.Client, fake: FakeCrm
) -> None:
    _post(http, "/bookings", KEY, BOOKING)
    other = "vxr-" + "b" * 32

    taken = _post(http, "/bookings", other, {**BOOKING, "call_id": "demo:call_002"})
    pre = _post(http, "/bookings", "vxr-" + "c" * 32, {**BOOKING, "slot_start": PREBOOKED})
    replay = _post(http, "/bookings", other, {**BOOKING, "call_id": "demo:call_002"})

    assert (taken.status_code, taken.json()) == (409, {"error": "slot_taken"})
    assert pre.status_code == CONFLICT
    assert replay.status_code == CONFLICT
    assert replay.headers["Idempotent-Replayed"] == "true"
    assert len(fake.bookings) == 1


def test_slots_reflect_bookings_stale_and_phantoms(http: httpx.Client, fake: FakeCrm) -> None:
    _post(http, "/bookings", KEY, BOOKING)

    def available(start: str) -> bool:
        slots = http.get("/slots").json()["slots"]
        (slot,) = [s for s in slots if s["start"] == start]
        return bool(slot["available"])

    assert not available(SLOT)
    fake.stale(SLOT)
    assert available(SLOT)  # stale: the CRM says free, POST would say 409
    fake.advertise("2027-03-05T11:30:00+03:00", "2027-03-05T12:30:00+03:00")
    assert available("2027-03-05T11:30:00+03:00")
    unknown = _post(
        http, "/bookings", "vxr-" + "d" * 32, {**BOOKING, "slot_start": "2027-03-05T11:30:00+03:00"}
    )
    assert unknown.json() == {"error": "unknown_slot"}


def test_lists_and_unknown_paths(http: httpx.Client, fake: FakeCrm) -> None:
    _post(http, "/complaints", KEY, COMPLAINT)

    assert [c["call_id"] for c in http.get("/complaints").json()["complaints"]] == ["demo:call_001"]
    assert http.get("/bookings").json() == {"bookings": []}
    assert http.get("/nope").status_code == NOT_FOUND
    assert http.post("/nope", content=b"{}").status_code == NOT_FOUND
    assert http.get("/health").json() == {"status": "ok", "chaos": True}


def test_scripted_500_and_429_store_nothing(http: httpx.Client, fake: FakeCrm) -> None:
    fake.script("POST /bookings", "500", "429", None)

    first = _post(http, "/bookings", KEY, BOOKING)
    second = _post(http, "/bookings", KEY, BOOKING)

    assert (first.status_code, first.json()) == (500, {"error": "internal_error"})
    assert (second.status_code, second.headers["Retry-After"]) == (429, "1")
    assert fake.bookings == []
    third = _post(http, "/bookings", KEY, BOOKING)
    assert (third.status_code, "Idempotent-Replayed" in third.headers) == (CREATED, False)


def test_scripted_timeout_and_connect_raise_and_store_nothing(
    http: httpx.Client, fake: FakeCrm
) -> None:
    fake.script("POST /bookings", "timeout", "connect")

    with pytest.raises(httpx.ReadTimeout):
        _post(http, "/bookings", KEY, BOOKING)
    with pytest.raises(httpx.ConnectError):
        _post(http, "/bookings", KEY, BOOKING)

    assert fake.bookings == []
    assert [r.status for r in fake.requests] == [None, None]


def test_lost_commits_then_drops_and_the_resend_replays(http: httpx.Client, fake: FakeCrm) -> None:
    fake.script("POST /complaints", "lost")

    with pytest.raises(httpx.RemoteProtocolError):
        _post(http, "/complaints", KEY, COMPLAINT)
    resend = _post(http, "/complaints", KEY, COMPLAINT)

    assert len(fake.complaints) == 1  # committed although the client heard nothing
    assert (resend.status_code, resend.headers["Idempotent-Replayed"]) == (CREATED, "true")
    assert resend.json()["id"] == fake.complaints[0]["id"]


def test_lost_does_not_apply_to_a_409(http: httpx.Client, fake: FakeCrm) -> None:
    fake.preoccupy(SLOT)
    fake.script("POST /bookings", "lost")

    response = _post(http, "/bookings", KEY, BOOKING)

    assert response.status_code == CONFLICT  # only a fresh 201 is dropped (the mock)


def test_get_slots_faults_and_unthrottled_reads(http: httpx.Client, fake: FakeCrm) -> None:
    fake.script("GET /slots", "500", "timeout")
    fake.script("GET /bookings", "500")  # never chaotic: not consumed

    assert http.get("/slots").status_code == SERVER_ERROR
    with pytest.raises(httpx.ReadTimeout):
        http.get("/slots")
    assert http.get("/bookings").status_code == OK
    assert http.get("/slots").status_code == OK


def test_requests_are_recorded_with_raw_bytes_key_and_timeout(fake: FakeCrm) -> None:
    raw = b'{"summary":"x","call_id":"c"}'
    with httpx.Client(base_url=BASE_URL, transport=fake.transport(), timeout=15.0) as http:
        http.post("/complaints", headers={"Idempotency-Key": KEY}, content=raw)
        http.get("/bookings")

    post, get = fake.requests
    assert (post.method, post.path, post.key, post.body, post.status) == (
        "POST",
        "/complaints",
        KEY,
        raw,
        CREATED,
    )
    assert post.timeout["read"] == READ_TIMEOUT_S
    assert (get.method, get.path, get.key, get.body) == ("GET", "/bookings", None, b"")
    assert (fake.count("POST", "/complaints"), len(fake.posts()), len(fake.posts("/bookings"))) == (
        1,
        1,
        0,
    )


def test_on_request_runs_before_the_request_is_handled(fake: FakeCrm) -> None:
    seen: list[tuple[str, str, int]] = []
    fake.on_request = lambda method, path, body: seen.append((method, path, len(fake.complaints)))

    with httpx.Client(base_url=BASE_URL, transport=fake.transport()) as http:
        _post(http, "/complaints", KEY, COMPLAINT)

    assert seen == [("POST", "/complaints", 0)]


def test_preload_creates_without_recording_or_chaos(fake: FakeCrm) -> None:
    fake.script("POST /complaints", "500")

    record = fake.preload("/complaints", KEY, COMPLAINT)

    assert record["call_id"] == "demo:call_001"
    assert fake.requests == []
    assert len(fake.complaints) == 1
