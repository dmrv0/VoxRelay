"""Task 2.2 (builder): edges of the pure error module that the acceptance tests do not reach."""

import inspect
import math
import typing
from datetime import UTC, datetime
from typing import Any

import pytest

import voxrelay.queue.claim as claim_module
import voxrelay.queue.errors as errors_module
from voxrelay.queue.errors import (
    RETRY_AFTER_CAP_S,
    AmbiguousError,
    RateLimitedError,
    Retry,
    RetryPolicy,
    StepError,
    TransientError,
    classify,
    classify_http_status,
    decide,
    parse_retry_after,
)
from voxrelay.queue.model import MAX_DELAY_S, ErrorClass, JobError

NOW = datetime(2026, 10, 21, 7, 27, tzinfo=UTC)
ONE_MINUTE = 60.0
HUNDRED_DIGITS = "9" * 400
HUGE_HINT_S = 1e9
ONE_DAY_S = 86_400.0
HUGE_N = 10_000


@pytest.mark.parametrize("zone", ["-0000", ""])
def test_http_date_without_a_zone_is_read_as_gmt(zone: str) -> None:
    value = f"Wed, 21 Oct 2026 07:28:00 {zone}".strip()

    assert parse_retry_after(value, NOW) == ONE_MINUTE


@pytest.mark.parametrize(
    "value",
    [
        "Wed, 31 Feb 2026 07:28:00 GMT",  # no such day
        "1 2 3",
        "1.",
        ".5",
        "1e3",
        "+5",
        "0x10",
        "٣",  # an Arabic-Indic digit is not an ASCII digit
        "5 seconds",
    ],
)
def test_parse_retry_after_rejects_lookalikes(value: str) -> None:
    assert parse_retry_after(value, NOW) is None


def test_parse_retry_after_caps_an_absurdly_long_number() -> None:
    assert parse_retry_after(HUNDRED_DIGITS, NOW) == RETRY_AFTER_CAP_S


def test_parse_retry_after_checks_the_clock_even_without_a_date() -> None:
    naive = datetime(2026, 10, 21, 7, 27)  # naive on purpose
    for value in ("1", None, "", "garbage"):
        with pytest.raises(ValueError):
            parse_retry_after(value, naive)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"base_s": math.inf, "cap_s": math.inf},
        {"base_s": 1.0, "cap_s": math.inf},
        {"base_s": math.nan},
        {"cap_s": math.nan},
        {"base_s": -1.0},
        {"max_attempts": -3},
        {"max_rate_limit_waits": -1},
    ],
)
def test_retry_policy_rejects_unusable_numbers(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)


def test_retry_policy_accepts_base_equal_to_cap() -> None:
    assert RetryPolicy(base_s=5.0, cap_s=5.0).cap_s == 5.0  # noqa: PLR2004


def test_error_messages_never_echo_a_value() -> None:
    marker = "SYNTHETIC-SECRET"
    for build in (
        lambda: TransientError("HTTP " + marker),
        lambda: RateLimitedError("http_429", retry_after_s=math.nan),
        lambda: classify_http_status(200, marker, NOW),
    ):
        with pytest.raises(ValueError) as caught:
            build()
        assert marker not in str(caught.value)


def test_step_error_can_wrap_any_prebuilt_job_error() -> None:
    job_error = JobError(ErrorClass.PERMANENT, "audio_truncated", "audio too short")

    wrapped = StepError(job_error)

    assert classify(wrapped) is job_error
    assert str(wrapped) == "audio_truncated"


def test_errors_module_is_pure() -> None:
    """No database, HTTP client or clock access: those are the edge's job (retry.py)."""
    source = inspect.getsource(errors_module)

    for forbidden in ("import psycopg", "import httpx", "from psycopg", "from httpx"):
        assert forbidden not in source
    assert "datetime.now" not in source
    assert "time.sleep" not in source


def _zero() -> float:
    return 0.0


def _one() -> float:
    return 1.0


def test_decide_caps_a_retry_after_hint_it_was_handed_directly() -> None:
    """A `RateLimitedError` built by hand skips `parse_retry_after`: `decide` caps it too."""
    policy = RetryPolicy()
    capped = Retry(RETRY_AFTER_CAP_S, refund_attempt=True, count_rate_limit_wait=True)

    rate_limited = RateLimitedError("http_429", retry_after_s=HUGE_HINT_S).error
    result = decide(rate_limited, attempt=1, rate_limited_waits=0, policy=policy, rand=_zero)

    assert result == capped


@pytest.mark.parametrize("error_class", [ErrorClass.TRANSIENT, ErrorClass.AMBIGUOUS])
def test_decide_caps_a_huge_hint_on_transient_and_ambiguous_errors_too(
    error_class: ErrorClass,
) -> None:
    error = JobError(error_class, "x_1", retry_after_s=HUGE_HINT_S)

    result = decide(error, attempt=1, rate_limited_waits=0, policy=RetryPolicy(), rand=_zero)

    assert result == Retry(RETRY_AFTER_CAP_S, refund_attempt=False, count_rate_limit_wait=False)


def test_max_delay_lives_in_the_pure_model_and_claim_still_exports_it() -> None:
    assert MAX_DELAY_S == ONE_DAY_S
    assert claim_module.MAX_DELAY_S == MAX_DELAY_S
    assert RETRY_AFTER_CAP_S <= MAX_DELAY_S


def test_retry_policy_rejects_a_cap_above_the_longest_schedulable_delay() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(base_s=1.0, cap_s=MAX_DELAY_S + 1)
    assert RetryPolicy(base_s=1.0, cap_s=MAX_DELAY_S).cap_s == MAX_DELAY_S


@pytest.mark.parametrize(
    "error",
    [
        RateLimitedError("http_429", retry_after_s=HUGE_HINT_S).error,
        TransientError("http_500").error,
        AmbiguousError("read_timeout").error,
    ],
)
def test_every_decided_delay_fits_what_schedule_retry_accepts(error: JobError) -> None:
    widest = RetryPolicy(
        max_attempts=HUGE_N, max_rate_limit_waits=HUGE_N, base_s=MAX_DELAY_S, cap_s=MAX_DELAY_S
    )

    for n in (1, 2, HUGE_N - 1):
        result = decide(error, attempt=n, rate_limited_waits=n, policy=widest, rand=_one)
        assert isinstance(result, Retry)
        assert 0.0 <= result.delay_s <= MAX_DELAY_S


@pytest.mark.parametrize("status", [200, 404, 429, 500, 599])
def test_classify_http_status_needs_an_aware_clock_for_every_status(status: int) -> None:
    naive = datetime(2026, 10, 21, 7, 27)  # naive on purpose
    for retry_after in (None, "1"):
        with pytest.raises(ValueError):
            classify_http_status(status, retry_after, naive)


def test_classify_takes_exceptions_not_base_exceptions() -> None:
    """The worker must not feed `KeyboardInterrupt` / `SystemExit` in: mypy stops it."""
    assert typing.get_type_hints(classify)["exc"] is Exception
