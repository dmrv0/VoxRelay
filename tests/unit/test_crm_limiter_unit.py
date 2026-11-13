"""Task 6.1: pure behaviour of the CRM rate limiter (fake connection and sleep, no DB)."""

import math
from typing import Any

import pytest

from voxrelay.crm.limiter import CRM_INTERVAL_MS, PostgresRateLimiter, crm_resource

RES = "crm:http://crm-mock:8080"


class _Result:
    def __init__(self, value: float) -> None:
        self._value = value

    def fetchone(self) -> tuple[float]:
        return (self._value,)


class FakeConn:
    def __init__(self, wait: float) -> None:
        self.wait = wait
        self.closed = False

    def execute(self, *_args: Any, **_kwargs: Any) -> _Result:
        return _Result(self.wait)

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "FakeConn":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _no_connect() -> Any:
    raise AssertionError("must not connect")


def test_default_interval_is_600ms() -> None:
    assert CRM_INTERVAL_MS == 600  # noqa: PLR2004 - the mock's 2 req/s limit, with headroom


def test_returned_wait_is_passed_to_sleep_unchanged() -> None:
    slept: list[float] = []
    conn = FakeConn(0.37)
    limiter = PostgresRateLimiter(lambda: conn, RES, sleep=slept.append)  # type: ignore[arg-type,return-value]

    assert limiter.acquire() == pytest.approx(0.37)
    assert slept == [pytest.approx(0.37)]


@pytest.mark.parametrize("interval", [0, -1, 60001])
def test_interval_out_of_range_rejected(interval: int) -> None:
    with pytest.raises(ValueError):
        PostgresRateLimiter(_no_connect, RES, interval)


@pytest.mark.parametrize("interval", [1, 60000])
def test_interval_bounds_accepted(interval: int) -> None:
    PostgresRateLimiter(_no_connect, RES, interval)


@pytest.mark.parametrize("seconds", [-1.0, math.nan, math.inf, -math.inf, 3601.0])
def test_penalize_rejects_bad_seconds_before_connecting(seconds: float) -> None:
    limiter = PostgresRateLimiter(_no_connect, RES)
    with pytest.raises(ValueError):
        limiter.penalize(seconds)


def test_crm_resource_normalises_url() -> None:
    assert crm_resource("http://crm-mock:8080/") == "crm:http://crm-mock:8080"
    assert crm_resource("http://crm-mock:8080") == "crm:http://crm-mock:8080"


@pytest.mark.parametrize("url", ["http://crm mock:8080", "http://x/" + "a" * 250, ""])
def test_crm_resource_rejects_bad_url_without_echo(url: str) -> None:
    with pytest.raises(ValueError) as info:
        crm_resource(url)
    assert url not in str(info.value) or url == ""
