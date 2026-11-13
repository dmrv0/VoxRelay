"""Map `httpx` failures and error statuses onto the queue's error classes (Task 3.2).

The pure rules live in `voxrelay.queue.errors` (`classify_http_status`, `classify_transport`); this
module is the thin, httpx-specific edge in front of them, shared by every HTTP provider (the Groq
speech-to-text client now, the CRM client in Task 6.2).

- `transport_failure` turns an `httpx.TransportError` into a `TransportFailure`, or `None` for the
  few it does not know (`LocalProtocolError`, `UnsupportedProtocol`: a bug in our request, not a
  network event). Callers re-raise those unchanged, and the worker classifies them as transient
  `unexpected_error`, bounded by `MAX_ATTEMPTS`.
- `status_step_error` turns an error response into the matching `StepError` subclass. It reads the
  status line and one header (`retry-after`) and never the body: provider text can echo a request,
  a name or a key, and nothing of it may reach a message, a log line or the database.
"""

from datetime import datetime
from typing import Final

import httpx

from voxrelay.queue.errors import (
    AmbiguousError,
    PermanentError,
    RateLimitedError,
    StepError,
    TransientError,
    TransportFailure,
    classify_http_status,
    classify_transport,
)
from voxrelay.queue.model import ErrorClass, JobError

# First match wins; none of these classes subclasses another. Anything else maps to `None`.
_TRANSPORT_FAILURES: Final[tuple[tuple[type[httpx.TransportError], TransportFailure], ...]] = (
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
)

_SIMPLE_ERRORS: Final[dict[ErrorClass, type[TransientError | AmbiguousError | PermanentError]]] = {
    ErrorClass.TRANSIENT: TransientError,
    ErrorClass.AMBIGUOUS: AmbiguousError,
    ErrorClass.PERMANENT: PermanentError,
}


def _step_error(error: JobError) -> StepError:
    """The `StepError` subclass for a classified error, so callers can catch by class."""
    if error.error_class is ErrorClass.RATE_LIMITED:
        return RateLimitedError(error.code, error.message, error.retry_after_s)
    return _SIMPLE_ERRORS[error.error_class](error.code, error.message)


def transport_failure(exc: httpx.TransportError) -> TransportFailure | None:
    """What went wrong on the wire, or `None` if `exc` is not a network event we model."""
    for error_type, failure in _TRANSPORT_FAILURES:
        if isinstance(exc, error_type):
            return failure
    return None


def transport_step_error(exc: httpx.TransportError, *, is_write: bool) -> StepError | None:
    """The `StepError` for a transport failure, or `None` when it is not one we model.

    `is_write` says whether resending could repeat a side effect: a read or write timeout, or a
    lost connection, is then `ambiguous` instead of `transient` (see `classify_transport`).
    """
    failure = transport_failure(exc)
    if failure is None:
        return None
    return _step_error(classify_transport(failure, is_write=is_write))


def status_step_error(response: httpx.Response, now: datetime) -> StepError:
    """The `StepError` for a 4xx/5xx response (`ValueError` for any other status).

    The body is never read (`response.text` / `.json()` would also pull in a streamed body), and
    only the `retry-after` header is: the message is `http status=<n>`, nothing the provider said.
    """
    retry_after = response.headers.get("retry-after")
    return _step_error(classify_http_status(response.status_code, retry_after, now))
