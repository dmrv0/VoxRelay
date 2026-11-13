"""Task 6.2 (builder's additions): `CrmClient` edges the acceptance tests leave open."""

import json
from collections.abc import Callable
from typing import Any, Final

import httpx
import pytest

from tests.fakes.crm import BASE_URL, FakeCrm, NoopLimiter, make_client, no_sleep, zero_rand
from voxrelay.crm.client import CrmClient, PostOutcome
from voxrelay.queue.errors import PermanentError, RateLimitedError, TransientError

KEY: Final = "vxr-" + "a" * 32
BODY: Final = b'{"call_id":"demo:call_001","summary":"s"}'
SENDS: Final = 3
Handler = Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler, limiter: NoopLimiter | None = None, **kwargs: Any) -> CrmClient:
    return CrmClient(
        BASE_URL,
        limiter or NoopLimiter(),
        transport=httpx.MockTransport(handler),
        sleep=no_sleep,
        rand=zero_rand,
        **kwargs,
    )


def _json(status: int, body: Any, headers: dict[str, str] | None = None) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=json.dumps(body).encode(), headers=headers)

    return handler


def test_max_sends_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_sends"):
        CrmClient(BASE_URL, NoopLimiter(), max_sends=0)


def test_on_send_runs_before_every_send_after_the_limiter() -> None:
    fake = FakeCrm()
    fake.script("POST /complaints", "500", "timeout", None)
    timeline: list[str] = []
    limiter = NoopLimiter()
    original = limiter.acquire

    def acquire() -> float:
        timeline.append("acquire")
        return original()

    limiter.acquire = acquire  # type: ignore[method-assign]
    fake.on_request = lambda method, path, body: timeline.append("send")
    client = make_client(fake, limiter)

    result = client.post("/complaints", KEY, BODY, on_send=lambda: timeline.append("on_send"))

    assert result.outcome is PostOutcome.SUCCESS
    assert timeline == ["acquire", "on_send", "send"] * SENDS
    client.close()


def test_an_on_send_that_raises_sends_nothing() -> None:
    fake = FakeCrm()
    client = make_client(fake)

    def refuse() -> None:
        raise PermissionError

    with pytest.raises(PermissionError):
        client.post("/complaints", KEY, BODY, on_send=refuse)

    assert fake.requests == []
    client.close()


def test_a_429_without_retry_after_does_not_penalize_but_is_rate_limited() -> None:
    limiter = NoopLimiter()
    client = _client(_json(429, {}), limiter)

    with pytest.raises(RateLimitedError) as excinfo:
        client.post("/complaints", KEY, BODY)

    assert excinfo.value.error.retry_after_s is None
    assert limiter.penalties == []
    client.close()


def test_408_is_retried_and_raised_as_transient() -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(1)
        return httpx.Response(408)

    client = _client(handler)

    with pytest.raises(TransientError) as excinfo:
        client.post("/complaints", KEY, BODY)

    assert (excinfo.value.error.code, len(seen)) == ("http_408", SENDS)
    client.close()


@pytest.mark.parametrize("body", [[], "text", {"error": 5}, {"error": None}, {}])
def test_a_422_with_an_unreadable_error_field_is_just_rejected(body: Any) -> None:
    client = _client(_json(422, body))

    result = client.post("/complaints", KEY, BODY)

    assert (result.outcome, result.status, result.record) == (PostOutcome.REJECTED, 422, None)
    client.close()


def test_a_422_that_is_not_json_is_just_rejected() -> None:
    client = _client(lambda request: httpx.Response(422, content=b"<html>"))

    assert client.post("/complaints", KEY, BODY).outcome is PostOutcome.REJECTED
    client.close()


@pytest.mark.parametrize("status", [404, 403, 302])
def test_a_read_that_does_not_answer_200_is_permanent(status: int) -> None:
    client = _client(lambda request: httpx.Response(status))

    for read in (client.get_slots, lambda: client.find_booking("c")):
        with pytest.raises(PermanentError) as excinfo:
            read()
        assert excinfo.value.error.code == f"http_{status}"
    client.close()


@pytest.mark.parametrize(
    "payload",
    [
        {"slots": "nope"},
        {"slots": [{"start": "x", "end": "y", "available": True}]},
        {"other": []},
        [],
    ],
)
def test_a_malformed_slot_list_is_a_bad_response(payload: Any) -> None:
    client = _client(_json(200, payload))

    with pytest.raises(PermanentError) as excinfo:
        client.get_slots()

    assert excinfo.value.error.code == "crm_bad_response"
    client.close()


@pytest.mark.parametrize(
    "payload",
    [{"bookings": "x"}, {"bookings": [1]}, {"other": []}, [], "text"],
)
def test_a_malformed_record_list_is_a_bad_response(payload: Any) -> None:
    client = _client(_json(200, payload))

    with pytest.raises(PermanentError) as excinfo:
        client.find_booking("c")

    assert excinfo.value.error.code == "crm_bad_response"
    client.close()


def test_a_read_body_that_is_not_json_is_a_bad_response() -> None:
    client = _client(lambda request: httpx.Response(200, content=b"<html>"))

    with pytest.raises(PermanentError) as excinfo:
        client.find_complaint("c")

    assert excinfo.value.error.code == "crm_bad_response"
    client.close()
