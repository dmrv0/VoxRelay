"""Task 2.2: pure error classification (step errors, HTTP statuses, transport failures, headers)."""

import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from voxrelay.queue.errors import (
    RETRY_AFTER_CAP_S,
    AmbiguousError,
    PermanentError,
    RateLimitedError,
    StepError,
    TransientError,
    TransportFailure,
    classify,
    classify_http_status,
    classify_transport,
    parse_retry_after,
)
from voxrelay.queue.model import ErrorClass, JobError

NOW = datetime(2026, 10, 21, 7, 27, tzinfo=UTC)
HTTP_DATE = "Wed, 21 Oct 2026 07:28:00 GMT"
MAX_MESSAGE = 200
RETRY_AFTER_7 = 7.0
EXPECTED_CAP = 3600.0
ONE_MINUTE = 60.0
SECONDS_2_5 = 2.5
SECONDS_3 = 3.0

TRANSIENT, PERMANENT = ErrorClass.TRANSIENT, ErrorClass.PERMANENT
HTTP_CASES = [
    (408, TRANSIENT, "http_408"),
    (500, TRANSIENT, "http_500"),
    (502, TRANSIENT, "http_502"),
    (503, TRANSIENT, "http_503"),
    (504, TRANSIENT, "http_504"),
    (599, TRANSIENT, "http_599"),
    (401, PERMANENT, "auth"),
    (403, PERMANENT, "auth"),
    (400, PERMANENT, "http_400"),
    (404, PERMANENT, "http_404"),
    (409, PERMANENT, "http_409"),
    (413, PERMANENT, "http_413"),
    (422, PERMANENT, "http_422"),
    (499, PERMANENT, "http_499"),
]
NOT_ERROR_STATUSES = [-1, 0, 99, 100, 200, 204, 301, 399, 600, 1000]
WRITE_AMBIGUOUS = {
    TransportFailure.READ_TIMEOUT,
    TransportFailure.WRITE_TIMEOUT,
    TransportFailure.CONNECTION_LOST,
}


class Boom(Exception):
    """An exception type the classifier has never heard of."""


class Hostile(Exception):
    """Its text is poison: classify must never ask for it."""

    def __str__(self) -> str:
        raise AssertionError("classify must not call str() on an exception")


def test_classify_step_errors() -> None:
    transient = classify(TransientError("http_500"))
    rate_limited = classify(RateLimitedError("http_429", retry_after_s=RETRY_AFTER_7))
    ambiguous = classify(AmbiguousError("read_timeout"))
    permanent = classify(PermanentError("audio_truncated"))

    assert (transient.error_class, transient.code) == (ErrorClass.TRANSIENT, "http_500")
    assert rate_limited.error_class is ErrorClass.RATE_LIMITED
    assert rate_limited.retry_after_s == RETRY_AFTER_7
    assert ambiguous.error_class is ErrorClass.AMBIGUOUS
    assert (permanent.error_class, permanent.code) == (ErrorClass.PERMANENT, "audio_truncated")
    assert str(PermanentError("audio_truncated")) == "audio_truncated"


def test_step_errors_carry_a_job_error_with_the_given_message() -> None:
    error = TransientError("http_503", "http status=503")

    assert isinstance(error, StepError)
    assert isinstance(error.error, JobError)
    assert error.error == JobError(ErrorClass.TRANSIENT, "http_503", "http status=503")
    assert classify(error) == error.error
    assert str(error) == "http_503"
    assert RateLimitedError("http_429").error.retry_after_s is None


def test_step_error_subclasses_classify_like_their_base() -> None:
    class QuotaError(RateLimitedError):
        pass

    assert classify(QuotaError("http_429")).error_class is ErrorClass.RATE_LIMITED


@pytest.mark.parametrize("error_type", [TransientError, AmbiguousError, PermanentError])
def test_step_error_rejects_bad_code(error_type: Callable[..., StepError]) -> None:
    for bad_code in ("HTTP 500", "", "a" * 65, "http_500\n"):
        with pytest.raises(ValueError):
            error_type(bad_code)
    with pytest.raises(ValueError):
        error_type("http_500", "x" * (MAX_MESSAGE + 1))


def test_rate_limited_error_validates_its_arguments() -> None:
    for bad in (-1.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            RateLimitedError("http_429", retry_after_s=bad)
    with pytest.raises(ValueError):
        RateLimitedError("HTTP 429")


def test_classify_unexpected_exception_carries_no_text() -> None:
    error = classify(RuntimeError("SYNTHETIC-SECRET 0532 000 00 00"))

    assert error == JobError(ErrorClass.TRANSIENT, "unexpected_error", "RuntimeError")
    assert "SYNTHETIC" not in repr(error)
    assert "0532" not in repr(error)
    assert classify(Boom("SYNTHETIC-SECRET 0532")) == JobError(
        ErrorClass.TRANSIENT, "unexpected_error", "Boom"
    )


def test_classify_never_reads_the_exception_text() -> None:
    assert classify(Hostile("SYNTHETIC-SECRET")).message == "Hostile"


def test_classify_truncates_a_huge_class_name() -> None:
    huge = type("A" * 300, (Exception,), {})

    error = classify(huge("SYNTHETIC-SECRET"))

    assert error.message == "A" * MAX_MESSAGE
    assert error.code == "unexpected_error"


@pytest.mark.parametrize(("status", "error_class", "code"), HTTP_CASES)
def test_classify_http_status(status: int, error_class: ErrorClass, code: str) -> None:
    error = classify_http_status(status, None, NOW)

    assert error.error_class is error_class
    assert error.code == code
    assert error.message == f"http status={status}"


def test_classify_http_429_reads_retry_after_like_crm_mock_sends_it() -> None:
    error = classify_http_status(429, "1", NOW)

    assert error.error_class is ErrorClass.RATE_LIMITED
    assert error.code == "http_429"
    assert error.message == "http status=429"
    assert error.retry_after_s == 1.0
    assert classify_http_status(429, None, NOW).retry_after_s is None
    assert classify_http_status(429, "garbage", NOW).retry_after_s is None
    assert classify_http_status(429, "7200", NOW).retry_after_s == RETRY_AFTER_CAP_S


@pytest.mark.parametrize("status", NOT_ERROR_STATUSES)
def test_classify_http_status_rejects_non_error_statuses(status: int) -> None:
    with pytest.raises(ValueError):
        classify_http_status(status, None, NOW)


def test_transport_failure_values() -> None:
    assert [failure.value for failure in TransportFailure] == [
        "connect_timeout",
        "connect_error",
        "pool_timeout",
        "read_timeout",
        "write_timeout",
        "connection_lost",
    ]


@pytest.mark.parametrize("failure", list(TransportFailure))
@pytest.mark.parametrize("is_write", [False, True])
def test_classify_transport(failure: TransportFailure, *, is_write: bool) -> None:
    error = classify_transport(failure, is_write=is_write)

    ambiguous = is_write and failure in WRITE_AMBIGUOUS
    assert error.error_class is (ErrorClass.AMBIGUOUS if ambiguous else ErrorClass.TRANSIENT)
    assert error.code == failure.value
    assert error.message == f"transport {failure.value}"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1", 1.0),
        ("0", 0.0),
        ("2.5", SECONDS_2_5),
        (" 3 ", SECONDS_3),
        ("7200", RETRY_AFTER_CAP_S),
        ("-1", None),
        ("abc", None),
        ("", None),
        ("   ", None),
        ("nan", None),
        ("inf", None),
        (None, None),
        ("Wed, 99 Foo 2026 99:99:99 GMT", None),
    ],
)
def test_parse_retry_after(value: str | None, expected: float | None) -> None:
    assert parse_retry_after(value, NOW) == expected


def test_parse_retry_after_http_date() -> None:
    assert parse_retry_after(HTTP_DATE, NOW) == ONE_MINUTE
    assert parse_retry_after(HTTP_DATE, NOW + timedelta(hours=1)) == 0.0
    istanbul_now = datetime(2026, 10, 21, 10, 27, tzinfo=ZoneInfo("Europe/Istanbul"))
    assert parse_retry_after(HTTP_DATE, istanbul_now) == ONE_MINUTE
    assert parse_retry_after("Wed, 21 Oct 2036 07:28:00 GMT", NOW) == RETRY_AFTER_CAP_S


def test_parse_retry_after_cap_is_one_hour() -> None:
    assert RETRY_AFTER_CAP_S == EXPECTED_CAP
    assert parse_retry_after("3600", NOW) == RETRY_AFTER_CAP_S
    assert parse_retry_after("3601", NOW) == RETRY_AFTER_CAP_S


def test_parse_retry_after_needs_an_aware_now_for_dates() -> None:
    with pytest.raises(ValueError):
        parse_retry_after(HTTP_DATE, datetime(2026, 10, 21, 7, 27))
