"""Task 2.2: retry-or-give-up decisions and their accounting flags (pure)."""

import dataclasses
from typing import Any

import pytest

from voxrelay.queue.errors import (
    GiveUp,
    Retry,
    RetryPolicy,
    backoff_s,
    decide,
)
from voxrelay.queue.model import ErrorClass, JobError

PERMANENT = JobError(ErrorClass.PERMANENT, "audio_truncated")
TRANSIENT = JobError(ErrorClass.TRANSIENT, "http_500")
AMBIGUOUS = JobError(ErrorClass.AMBIGUOUS, "read_timeout")
RATE_LIMITED = JobError(ErrorClass.RATE_LIMITED, "http_429")
POLICY = RetryPolicy()
LIMIT_ATTEMPT = 6
LIMIT_WAITS = 50
SIXTH = 6
SEVENTH = 7
FIFTH = 5
THIRD = 3
RETRY_AFTER_30 = 30.0
RETRY_AFTER_5 = 5.0
BACKOFF_1 = 2.0
BACKOFF_5 = 32.0
BACKOFF_ATTEMPT_3 = 16.0
SMALL_LIMIT = 3


def _half() -> float:
    return 0.5


def _zero() -> float:
    return 0.0


def _one() -> float:
    return 1.0


def _decide(
    error: JobError, *, attempt: int = 1, waits: int = 0, policy: RetryPolicy = POLICY
) -> Retry | GiveUp:
    return decide(error, attempt=attempt, rate_limited_waits=waits, policy=policy, rand=_half)


def test_policy_defaults() -> None:
    policy = RetryPolicy()

    assert (policy.max_attempts, policy.max_rate_limit_waits) == (LIMIT_ATTEMPT, LIMIT_WAITS)
    assert (policy.base_s, policy.cap_s) == (2.0, 300.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.max_attempts = 1  # type: ignore[misc]


def test_permanent_gives_up_immediately() -> None:
    assert _decide(PERMANENT, attempt=1) == GiveUp()
    assert _decide(PERMANENT, attempt=1, waits=LIMIT_WAITS - 1) == GiveUp()


@pytest.mark.parametrize("error", [TRANSIENT, AMBIGUOUS])
def test_transient_retries_with_growing_backoff(error: JobError) -> None:
    assert _decide(error, attempt=1) == Retry(BACKOFF_1, False, False)
    assert _decide(error, attempt=FIFTH) == Retry(BACKOFF_5, False, False)
    first = _decide(error, attempt=1)
    second = _decide(error, attempt=2)
    assert isinstance(first, Retry)
    assert isinstance(second, Retry)
    assert second.delay_s > first.delay_s


@pytest.mark.parametrize("error", [TRANSIENT, AMBIGUOUS])
def test_exhausted_retries_mark_failed(error: JobError) -> None:
    assert _decide(error, attempt=SIXTH) == GiveUp()
    assert _decide(error, attempt=SEVENTH) == GiveUp()
    assert isinstance(_decide(error, attempt=FIFTH), Retry)


def test_exhaustion_follows_the_policy_not_a_constant() -> None:
    policy = RetryPolicy(max_attempts=SMALL_LIMIT)

    assert isinstance(_decide(TRANSIENT, attempt=SMALL_LIMIT - 1, policy=policy), Retry)
    assert _decide(TRANSIENT, attempt=SMALL_LIMIT, policy=policy) == GiveUp()


@pytest.mark.parametrize("error_class", [ErrorClass.TRANSIENT, ErrorClass.AMBIGUOUS])
def test_retry_after_is_a_floor(error_class: ErrorClass) -> None:
    floored = JobError(error_class, "x_1", retry_after_s=RETRY_AFTER_30)
    small = JobError(error_class, "x_1", retry_after_s=1.0)

    assert decide(floored, attempt=1, rate_limited_waits=0, policy=POLICY, rand=_zero) == Retry(
        RETRY_AFTER_30, False, False
    )
    assert decide(small, attempt=THIRD, rate_limited_waits=0, policy=POLICY, rand=_one) == Retry(
        BACKOFF_ATTEMPT_3, False, False
    )


def test_rate_limited_does_not_consume_attempts() -> None:
    plain = _decide(RATE_LIMITED, attempt=SIXTH, waits=0)
    with_header = _decide(
        JobError(ErrorClass.RATE_LIMITED, "http_429", retry_after_s=RETRY_AFTER_5),
        attempt=SIXTH,
        waits=0,
    )

    assert plain == Retry(backoff_s(1, _half), True, True)
    assert plain == Retry(BACKOFF_1, refund_attempt=True, count_rate_limit_wait=True)
    assert with_header == Retry(
        max(RETRY_AFTER_5, backoff_s(1, _half)), refund_attempt=True, count_rate_limit_wait=True
    )


def test_rate_limited_backoff_grows_with_the_waits_so_far_not_the_attempt() -> None:
    result = _decide(RATE_LIMITED, attempt=1, waits=THIRD)

    assert result == Retry(backoff_s(THIRD + 1, _half), True, True)
    assert _decide(RATE_LIMITED, attempt=SEVENTH, waits=THIRD) == result


def test_rate_limited_waits_bounded() -> None:
    assert isinstance(_decide(RATE_LIMITED, waits=LIMIT_WAITS - 1), Retry)
    assert _decide(RATE_LIMITED, waits=LIMIT_WAITS) == GiveUp()
    assert _decide(RATE_LIMITED, waits=LIMIT_WAITS + 1) == GiveUp()
    small = RetryPolicy(max_rate_limit_waits=SMALL_LIMIT)
    assert isinstance(_decide(RATE_LIMITED, waits=SMALL_LIMIT - 1, policy=small), Retry)
    assert _decide(RATE_LIMITED, waits=SMALL_LIMIT, policy=small) == GiveUp()


def test_retry_and_give_up_are_frozen_values() -> None:
    retry = Retry(1.5, False, True)

    assert (retry.delay_s, retry.refund_attempt, retry.count_rate_limit_wait) == (1.5, False, True)
    assert retry == Retry(1.5, False, True)
    assert GiveUp() == GiveUp()
    with pytest.raises(dataclasses.FrozenInstanceError):
        retry.delay_s = 2.0  # type: ignore[misc]


def test_decide_rejects_bad_counters() -> None:
    with pytest.raises(ValueError):
        _decide(TRANSIENT, attempt=0)
    with pytest.raises(ValueError):
        _decide(TRANSIENT, attempt=-1)
    with pytest.raises(ValueError):
        _decide(RATE_LIMITED, waits=-1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_attempts": 0},
        {"max_rate_limit_waits": 0},
        {"base_s": 0.0},
        {"cap_s": 0.0},
        {"base_s": 2.0, "cap_s": 1.0},
    ],
)
def test_retry_policy_rejects_bad_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        RetryPolicy(**kwargs)
