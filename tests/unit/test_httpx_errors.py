"""Task 3.2: mapping httpx failures and statuses onto the queue's error classes."""

from collections.abc import Iterator
from datetime import UTC, datetime

import httpx
import pytest

from voxrelay.httpx_errors import status_step_error, transport_failure, transport_step_error
from voxrelay.queue.errors import StepError, TransportFailure
from voxrelay.queue.model import ErrorClass

MARKER = "SENTETIKMARKERQX"
NOW = datetime(2027, 3, 17, 12, 0, tzinfo=UTC)
REQUEST = httpx.Request("POST", "https://example.invalid/stt")
RETRY_AFTER_S = 7.0

MAPPED: list[tuple[type[httpx.TransportError], TransportFailure]] = [
    (httpx.ConnectTimeout, TransportFailure.CONNECT_TIMEOUT),
    (httpx.ConnectError, TransportFailure.CONNECT_ERROR),
    (httpx.ProxyError, TransportFailure.CONNECT_ERROR),
    (httpx.PoolTimeout, TransportFailure.POOL_TIMEOUT),
    (httpx.ReadTimeout, TransportFailure.READ_TIMEOUT),
    (httpx.WriteTimeout, TransportFailure.WRITE_TIMEOUT),
    (httpx.ReadError, TransportFailure.CONNECTION_LOST),
    (httpx.WriteError, TransportFailure.CONNECTION_LOST),
    (httpx.CloseError, TransportFailure.CONNECTION_LOST),
    (httpx.RemoteProtocolError, TransportFailure.CONNECTION_LOST),
]


def _response(
    status: int,
    *,
    headers: dict[str, str] | None = None,
    body: dict[str, str] | None = None,
    stream: httpx.SyncByteStream | None = None,
) -> httpx.Response:
    if stream is not None:
        return httpx.Response(status, request=REQUEST, stream=stream)
    return httpx.Response(status, request=REQUEST, headers=headers, json=body)


@pytest.mark.parametrize(("error_type", "failure"), MAPPED)
def test_transport_failure_table(
    error_type: type[httpx.TransportError], failure: TransportFailure
) -> None:
    assert transport_failure(error_type("synthetic", request=REQUEST)) is failure


@pytest.mark.parametrize("error_type", [httpx.LocalProtocolError, httpx.UnsupportedProtocol])
def test_unmapped_transport_errors_are_none(error_type: type[httpx.TransportError]) -> None:
    exc = error_type("synthetic", request=REQUEST)

    assert transport_failure(exc) is None
    assert transport_step_error(exc, is_write=False) is None


def test_transport_step_error_read_vs_write() -> None:
    timeout = httpx.ReadTimeout("synthetic", request=REQUEST)
    refused = httpx.ConnectError("synthetic", request=REQUEST)

    read = transport_step_error(timeout, is_write=False)
    write = transport_step_error(timeout, is_write=True)
    connect_read = transport_step_error(refused, is_write=False)
    connect_write = transport_step_error(refused, is_write=True)

    assert read is not None
    assert write is not None
    assert connect_read is not None
    assert connect_write is not None
    assert (read.error.error_class, read.error.code) == (ErrorClass.TRANSIENT, "read_timeout")
    assert (write.error.error_class, write.error.code) == (ErrorClass.AMBIGUOUS, "read_timeout")
    for error in (connect_read, connect_write):
        assert (error.error.error_class, error.error.code) == (
            ErrorClass.TRANSIENT,
            "connect_error",
        )


def test_status_step_error_rate_limited_carries_the_hint() -> None:
    error = status_step_error(_response(429, headers={"retry-after": "7"}), NOW)

    assert isinstance(error, StepError)
    assert error.error.error_class is ErrorClass.RATE_LIMITED
    assert (error.error.code, error.error.retry_after_s) == ("http_429", RETRY_AFTER_S)


@pytest.mark.parametrize("status", [401, 403])
def test_status_step_error_auth_is_permanent(status: int) -> None:
    error = status_step_error(_response(status), NOW)

    assert error.error.error_class is ErrorClass.PERMANENT
    assert (error.error.code, error.error.message) == ("auth", f"http status={status}")


@pytest.mark.parametrize("status", [500, 502, 503, 408])
def test_status_step_error_server_side_is_transient(status: int) -> None:
    error = status_step_error(_response(status), NOW)

    assert error.error.error_class is ErrorClass.TRANSIENT
    assert error.error.code == f"http_{status}"


@pytest.mark.parametrize("status", [400, 404, 413, 422])
def test_status_step_error_other_client_errors_are_permanent(status: int) -> None:
    error = status_step_error(_response(status), NOW)

    assert error.error.error_class is ErrorClass.PERMANENT
    assert error.error.code == f"http_{status}"


def test_status_step_error_never_echoes_the_body() -> None:
    error = status_step_error(_response(500, body={"error": MARKER}), NOW)

    assert MARKER not in error.error.message
    assert MARKER not in error.error.code
    assert MARKER not in str(error)
    assert MARKER not in repr(error)


class _ExplodingStream(httpx.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        raise AssertionError("the error body must not be read")


def test_status_step_error_never_reads_body() -> None:
    response = _response(503, stream=_ExplodingStream())

    error = status_step_error(response, NOW)

    assert error.error.code == "http_503"
