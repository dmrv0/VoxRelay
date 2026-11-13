"""Task 2.2: full-jitter exponential backoff (pure)."""

import math
from collections.abc import Callable

import pytest

from voxrelay.queue.errors import (
    BACKOFF_BASE_S,
    BACKOFF_CAP_S,
    MAX_ATTEMPTS,
    MAX_RATE_LIMIT_WAITS,
    RETRY_AFTER_CAP_S,
    backoff_s,
    default_rand,
)

DRAWS = 1000
HUGE_N = 10_000
DEFAULT_MAX_ATTEMPTS = 6
DEFAULT_MAX_WAITS = 50
DEFAULT_BASE_S = 2.0
DEFAULT_CAP_S = 300.0
DEFAULT_RETRY_AFTER_CAP_S = 3600.0
CUSTOM_CAP_S = 3.0
BASE_N = 5
BASE_VALUE_S = 32.0
CAPPED_N = 8
CAPPED_VALUE_S = 150.0
FIRST_VALUE_S = 2.0


def _zero() -> float:
    return 0.0


def _half() -> float:
    return 0.5


def _one() -> float:
    return 1.0


def _const(value: float) -> Callable[[], float]:
    return lambda: value


def _ceiling(n: int) -> float:
    return min(300.0, 2.0 * 2.0**n)


def test_backoff_defaults_are_the_planned_numbers() -> None:
    assert MAX_ATTEMPTS == DEFAULT_MAX_ATTEMPTS
    assert MAX_RATE_LIMIT_WAITS == DEFAULT_MAX_WAITS
    assert BACKOFF_BASE_S == DEFAULT_BASE_S
    assert BACKOFF_CAP_S == DEFAULT_CAP_S
    assert RETRY_AFTER_CAP_S == DEFAULT_RETRY_AFTER_CAP_S


@pytest.mark.parametrize("n", range(13))
@pytest.mark.parametrize("u", [0.0, 0.5, 1.0])
def test_backoff_jitter_bounds(n: int, u: float) -> None:
    assert backoff_s(n, lambda: u) == _ceiling(n) * u


def test_backoff_spot_values() -> None:
    assert backoff_s(1, _half) == FIRST_VALUE_S
    assert backoff_s(BASE_N, _half) == BASE_VALUE_S
    assert backoff_s(CAPPED_N, _half) == CAPPED_VALUE_S  # 512 capped at 300, halved
    assert backoff_s(HUGE_N, _one) == DEFAULT_CAP_S  # no float overflow for a huge exponent
    assert backoff_s(0, _one) == DEFAULT_BASE_S


@pytest.mark.parametrize("n", [0, 3, 12])
def test_default_rand_draws_stay_inside_the_window(n: int) -> None:
    draws = [backoff_s(n, default_rand) for _ in range(DRAWS)]

    assert all(0.0 <= draw <= _ceiling(n) for draw in draws)
    assert len(set(draws)) > 1, "default_rand must actually jitter"


def test_default_rand_is_a_unit_interval_float() -> None:
    values = [default_rand() for _ in range(DRAWS)]

    assert all(isinstance(value, float) and 0.0 <= value <= 1.0 for value in values)


def test_backoff_honours_custom_base_and_cap() -> None:
    assert backoff_s(1, _one, base_s=1.0, cap_s=100.0) == FIRST_VALUE_S
    assert backoff_s(2, _one, base_s=1.0, cap_s=CUSTOM_CAP_S) == CUSTOM_CAP_S
    assert backoff_s(0, _zero, base_s=1.0, cap_s=CUSTOM_CAP_S) == 0.0


def test_backoff_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        backoff_s(-1, _half)
    for bad in (-0.1, 1.5, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            backoff_s(1, _const(bad))
