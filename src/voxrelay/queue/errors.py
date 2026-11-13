"""Pure error classification and retry decisions (no I/O: no database, no HTTP client, no clock).

A failed step is reduced to a `JobError` (class + code + a message built from constants) before it
is stored or logged; this module is where that reduction and the retry-or-give-up decision live,
so both can be tested without a database. The write side is `voxrelay.queue.retry`.

- Steps raise a `StepError` subclass on purpose (`TransientError`, `AmbiguousError`,
  `PermanentError`, `RateLimitedError`); each carries its `JobError`. Provider modules turn their
  client's statuses and exceptions into one with `classify_http_status` / `classify_transport`.
- `classify` also accepts any other exception. Those are bugs or infrastructure blips
  (`psycopg.OperationalError`, `OSError`): `transient`, code `unexpected_error`, and the class
  *name* as the only message. The exception's own text is never read: it may hold a transcript
  fragment, a name, a number or a key.
- `decide` applies the rules of PLAN section 6: `permanent` fails at once, `rate_limited` waits
  without consuming an attempt (bounded, so a quota that never recovers still ends as `failed`),
  `transient` / `ambiguous` consume an attempt and retry with full-jitter exponential backoff
  floored at the provider's `Retry-After`.
"""

import math
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum
from typing import Final

from voxrelay.queue.model import MAX_DELAY_S, MAX_MESSAGE_CHARS, ErrorClass, JobError

MAX_ATTEMPTS: Final = 6
MAX_RATE_LIMIT_WAITS: Final = 50
BACKOFF_BASE_S: Final = 2.0
BACKOFF_CAP_S: Final = 300.0
# A broken or hostile `Retry-After` (say, ten years) must not park a job out of sight.
RETRY_AFTER_CAP_S: Final = 3600.0

UNEXPECTED_ERROR_CODE: Final = "unexpected_error"
AUTH_ERROR_CODE: Final = "auth"

# 2 ** 64 s is far past any cap; limiting the exponent keeps a huge `n` from overflowing a float.
_MAX_EXPONENT: Final = 64
# ASCII digits only: `\d` alone would also match other scripts' digits.
_DECIMAL_SECONDS_RE: Final = re.compile(r"\d+(?:\.\d+)?", re.ASCII)
_HTTP_TOO_MANY_REQUESTS: Final = 429
_HTTP_REQUEST_TIMEOUT: Final = 408
_HTTP_AUTH_STATUSES: Final = frozenset({401, 403})


class StepError(Exception):
    """Base of the errors a step raises on purpose; `error` is what gets stored and logged.

    `str(exc)` is the error code, never provider text. The subclasses take a `code` (an identifier)
    and an optional `message`; the message must be a constant or be built only from status numbers
    and enum values, never from provider text, transcript text, names, numbers or keys.
    """

    error: JobError

    def __init__(self, error: JobError) -> None:
        super().__init__(error.code)
        self.error = error


class TransientError(StepError):
    """Worth retrying (5xx, 408, connection errors before send, read timeouts); uses an attempt.

    `message`: a constant, or built from status numbers / enum values only; never provider text.
    """

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(JobError(ErrorClass.TRANSIENT, code, message))


class AmbiguousError(StepError):
    """A write may or may not have happened (timeout or reset after send); uses an attempt.

    `message`: a constant, or built from status numbers / enum values only; never provider text.
    """

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(JobError(ErrorClass.AMBIGUOUS, code, message))


class PermanentError(StepError):
    """Retrying cannot help (bad request, bad credentials, corrupt input); fails the job now.

    `message`: a constant, or built from status numbers / enum values only; never provider text.
    """

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(JobError(ErrorClass.PERMANENT, code, message))


class RateLimitedError(StepError):
    """The provider said slow down; does not use an attempt. `retry_after_s` is its hint.

    `message`: a constant, or built from status numbers / enum values only; never provider text.
    `decide` caps the hint at `RETRY_AFTER_CAP_S` however the error was built.
    """

    def __init__(self, code: str, message: str = "", retry_after_s: float | None = None) -> None:
        super().__init__(JobError(ErrorClass.RATE_LIMITED, code, message, retry_after_s))


class TransportFailure(StrEnum):
    """What went wrong on the wire, independent of the HTTP client that reported it."""

    CONNECT_TIMEOUT = "connect_timeout"
    CONNECT_ERROR = "connect_error"
    POOL_TIMEOUT = "pool_timeout"
    READ_TIMEOUT = "read_timeout"
    WRITE_TIMEOUT = "write_timeout"
    CONNECTION_LOST = "connection_lost"


# Failures after which the request may have reached the server. A write that hit one of these
# is ambiguous (it may have been applied); the others happened before anything was sent.
_MAYBE_SENT: Final = frozenset(
    {
        TransportFailure.READ_TIMEOUT,
        TransportFailure.WRITE_TIMEOUT,
        TransportFailure.CONNECTION_LOST,
    }
)


def classify(exc: Exception) -> JobError:
    """The `JobError` for any exception: a `StepError`'s own, else transient `unexpected_error`.

    Only `type(exc).__name__` (cut to 200 characters) is used; `str(exc)` and `exc.args` are never
    read, so exception text cannot reach the database or a log line. The parameter is `Exception`,
    not `BaseException`: `KeyboardInterrupt` and `SystemExit` mean "stop", not "retry", and the
    type checker rejects a caller that feeds them in.
    """
    if isinstance(exc, StepError):
        return exc.error
    name = type(exc).__name__[:MAX_MESSAGE_CHARS]
    return JobError(ErrorClass.TRANSIENT, UNEXPECTED_ERROR_CODE, name)


def _require_aware(now: datetime) -> None:
    if now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")


def classify_http_status(status: int, retry_after: str | None, now: datetime) -> JobError:
    """The `JobError` for an HTTP error status (`ValueError` for anything that is not one).

    429 is `rate_limited` and carries the parsed `Retry-After`; 408 and 5xx are `transient`;
    401/403 are `permanent` with code `auth` (an operator fixes the key and reprocesses); any other
    4xx is `permanent` as `http_<status>`. The message is always `http status=<status>`. A naive
    `now` is a caller bug (`ValueError`) for every status, not only for 429 where it is read.
    """
    _require_aware(now)
    message = f"http status={status}"
    if status == _HTTP_TOO_MANY_REQUESTS:
        retry_after_s = parse_retry_after(retry_after, now)
        return JobError(ErrorClass.RATE_LIMITED, "http_429", message, retry_after_s)
    if status == _HTTP_REQUEST_TIMEOUT or 500 <= status <= 599:  # noqa: PLR2004 - 5xx range
        return JobError(ErrorClass.TRANSIENT, f"http_{status}", message)
    if status in _HTTP_AUTH_STATUSES:
        return JobError(ErrorClass.PERMANENT, AUTH_ERROR_CODE, message)
    if 400 <= status <= 499:  # noqa: PLR2004 - 4xx range
        return JobError(ErrorClass.PERMANENT, f"http_{status}", message)
    raise ValueError("not an HTTP error status")


def classify_transport(failure: TransportFailure, *, is_write: bool) -> JobError:
    """The `JobError` for a transport failure; `ambiguous` only for a write that may have landed.

    Connect timeouts, connect errors and pool timeouts mean nothing was sent: `transient` for
    reads and writes alike. Read/write timeouts and a lost connection are `ambiguous` for a write
    (same key and body are resent) and `transient` for a read.
    """
    ambiguous = is_write and failure in _MAYBE_SENT
    error_class = ErrorClass.AMBIGUOUS if ambiguous else ErrorClass.TRANSIENT
    return JobError(error_class, failure.value, f"transport {failure.value}")


def _seconds_until_http_date(text: str, now: datetime) -> float | None:
    """Seconds from `now` to an HTTP-date (`0.0` if past); `None` if `text` is not a date."""
    try:
        moment = parsedate_to_datetime(text)
    except (TypeError, ValueError, OverflowError):
        return None
    if moment.tzinfo is None:  # no zone given ("-0000"): HTTP dates are GMT
        moment = moment.replace(tzinfo=UTC)
    return max(0.0, (moment - now).total_seconds())


def parse_retry_after(value: str | None, now: datetime) -> float | None:
    """Seconds to wait per a `Retry-After` header, capped at `RETRY_AFTER_CAP_S` (`None`: unusable).

    Accepts non-negative decimal seconds (`"1"`, `"2.5"`, surrounding whitespace allowed) and an
    HTTP-date (seconds from `now`, `0.0` if already past). Missing, blank, negative, `nan`, `inf`
    and anything unparseable give `None`. A naive `now` is a caller bug (`ValueError`), checked
    even when the value needs no clock.
    """
    _require_aware(now)
    text = (value or "").strip()
    if not text:
        return None
    if _DECIMAL_SECONDS_RE.fullmatch(text):
        seconds: float | None = float(text)
    else:
        seconds = _seconds_until_http_date(text, now)
    if seconds is None:
        return None
    return min(seconds, RETRY_AFTER_CAP_S)


def default_rand() -> float:
    """A uniform draw in `[0, 1)` for backoff jitter."""
    return random.random()  # noqa: S311 - jitter spreads retries out, it is not a security token


def backoff_s(
    n: int,
    rand: Callable[[], float],
    *,
    base_s: float = BACKOFF_BASE_S,
    cap_s: float = BACKOFF_CAP_S,
) -> float:
    """Full-jitter exponential backoff: `min(cap_s, base_s * 2**n)` scaled by one draw of `rand`.

    `ValueError` if `n < 0` or the draw is outside `[0, 1]` (nan included). The exponent is
    limited to 64, far past any cap, so a huge `n` cannot overflow a float.
    """
    if n < 0:
        raise ValueError("backoff exponent must not be negative")
    draw = rand()
    if not 0.0 <= draw <= 1.0:
        raise ValueError("jitter draw must be within [0, 1]")
    return min(cap_s, base_s * 2.0 ** min(n, _MAX_EXPONENT)) * draw


@dataclass(frozen=True)
class RetryPolicy:
    """Limits and backoff shape for `decide`; `ValueError` unless every number is usable.

    `cap_s` may not exceed `MAX_DELAY_S` (one day), so every delay `decide` returns is one
    `schedule_retry` accepts: the largest is `max(cap_s, RETRY_AFTER_CAP_S)`.
    """

    max_attempts: int = MAX_ATTEMPTS
    max_rate_limit_waits: int = MAX_RATE_LIMIT_WAITS
    base_s: float = BACKOFF_BASE_S
    cap_s: float = BACKOFF_CAP_S

    def __post_init__(self) -> None:
        if self.max_attempts < 1 or self.max_rate_limit_waits < 1:
            raise ValueError("retry limits must be at least 1")
        if not (math.isfinite(self.base_s) and math.isfinite(self.cap_s)):
            raise ValueError("backoff times must be finite")
        if not 0 < self.base_s <= self.cap_s <= MAX_DELAY_S:
            raise ValueError("backoff needs 0 < base <= cap <= one day")


@dataclass(frozen=True)
class Retry:
    """Try again after `delay_s`. The flags say how the claim's counters are corrected."""

    delay_s: float
    refund_attempt: bool  # True only for rate_limited: the claim's attempt is given back
    count_rate_limit_wait: bool  # True only for rate_limited: one more bounded wait


@dataclass(frozen=True)
class GiveUp:
    """Stop: the job ends `failed` with the error it already has (class and code are kept)."""


def decide(
    error: JobError,
    *,
    attempt: int,
    rate_limited_waits: int,
    policy: RetryPolicy,
    rand: Callable[[], float],
) -> Retry | GiveUp:
    """Retry or give up after `error` on try number `attempt` (1-based, counted at claim).

    - `permanent`: give up.
    - `rate_limited`: give up once `rate_limited_waits` reached the policy's limit; otherwise wait
      `max(retry_after, backoff(rate_limited_waits + 1))` without consuming the attempt.
    - `transient` / `ambiguous`: give up once `attempt` reached `max_attempts`; otherwise wait
      `max(retry_after, backoff(attempt))`.

    After exhaustion the job keeps the original class and code (`attempts` shows why it ended).
    `ValueError` for `attempt < 1` or `rate_limited_waits < 0`.
    """
    if attempt < 1 or rate_limited_waits < 0:
        raise ValueError("invalid retry counters")
    # Capped here as well as in `parse_retry_after`: a `RateLimitedError` built by hand never
    # went through the parser, and a hostile hint must not park a job out of sight.
    hint = min(error.retry_after_s or 0.0, RETRY_AFTER_CAP_S)
    if error.error_class is ErrorClass.PERMANENT:
        return GiveUp()
    if error.error_class is ErrorClass.RATE_LIMITED:
        if rate_limited_waits >= policy.max_rate_limit_waits:
            return GiveUp()
        wait = backoff_s(rate_limited_waits + 1, rand, base_s=policy.base_s, cap_s=policy.cap_s)
        return Retry(max(hint, wait), refund_attempt=True, count_rate_limit_wait=True)
    if attempt >= policy.max_attempts:  # transient or ambiguous
        return GiveUp()
    wait = backoff_s(attempt, rand, base_s=policy.base_s, cap_s=policy.cap_s)
    return Retry(max(hint, wait), refund_attempt=False, count_rate_limit_wait=False)
