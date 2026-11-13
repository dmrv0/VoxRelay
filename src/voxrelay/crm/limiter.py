"""Shared Postgres rate limiter: one row per resource serialises every worker's requests.

`acquire` reserves the next slot in one autocommit statement on its own connection and sleeps
outside any transaction. The wait is computed by the database so Python and Postgres clocks never
mix. Errors carry fixed text; nothing is logged here.
"""

import math
import re
import time
from collections.abc import Callable
from typing import Final

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.queue.errors import RETRY_AFTER_CAP_S

CRM_INTERVAL_MS: Final = 600
_MIN_INTERVAL_MS: Final = 1
_MAX_INTERVAL_MS: Final = 60000
_MAX_RESOURCE_LEN: Final = 200
_RESOURCE_RE: Final = re.compile(r"^[a-z]+:[A-Za-z0-9._:/-]{1,200}$")

_ACQUIRE_SQL: Final = """
INSERT INTO rate_limits AS r (resource, next_at, interval_ms)
VALUES (%(res)s, clock_timestamp() + make_interval(secs => %(iv)s::float8 / 1000.0), %(iv)s::int)
ON CONFLICT (resource) DO UPDATE
   SET next_at = greatest(r.next_at, clock_timestamp())
                 + make_interval(secs => %(iv)s::float8 / 1000.0),
       interval_ms = %(iv)s::int, updated_at = now()
RETURNING greatest(0, extract(epoch FROM (
    r.next_at - make_interval(secs => %(iv)s::float8 / 1000.0) - clock_timestamp()
)))::float8
"""

_PENALIZE_SQL: Final = """
INSERT INTO rate_limits AS r (resource, next_at, interval_ms)
VALUES (%(res)s, clock_timestamp() + make_interval(secs => %(s)s::float8), %(iv)s::int)
ON CONFLICT (resource) DO UPDATE
   SET next_at = greatest(r.next_at, clock_timestamp() + make_interval(secs => %(s)s::float8)),
       updated_at = now()
"""


def crm_resource(base_url: str) -> str:
    """Resource key for a CRM base URL (trailing slashes dropped); `ValueError` if unusable."""
    resource = "crm:" + base_url.rstrip("/")
    if not _RESOURCE_RE.fullmatch(resource):
        raise ValueError("CRM base URL cannot be used as a rate-limit resource")
    return resource


class PostgresRateLimiter:
    """Hands out one request slot per `interval_ms` across every process sharing the database."""

    def __init__(
        self,
        connect: Callable[[], Connection[TupleRow]],
        resource: str,
        interval_ms: int = CRM_INTERVAL_MS,
        *,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not _MIN_INTERVAL_MS <= interval_ms <= _MAX_INTERVAL_MS:
            raise ValueError("interval_ms must be between 1 and 60000")
        self._connect = connect
        self._resource = resource
        self._interval_ms = interval_ms
        self._sleep = sleep

    def acquire(self) -> float:
        """Block until this caller's slot; returns the seconds slept."""
        with self._connect() as conn:
            row = conn.execute(
                _ACQUIRE_SQL, {"res": self._resource, "iv": self._interval_ms}
            ).fetchone()
        wait = float(row[0]) if row is not None else 0.0
        self._sleep(wait)
        return wait

    def penalize(self, seconds: float) -> None:
        """Retry-After: nobody sends before now() + seconds (never shortens a longer queue)."""
        if not math.isfinite(seconds) or not 0 <= seconds <= RETRY_AFTER_CAP_S:
            raise ValueError("penalty must be finite and within 0..RETRY_AFTER_CAP_S seconds")
        with self._connect() as conn:
            conn.execute(
                _PENALIZE_SQL,
                {"res": self._resource, "iv": self._interval_ms, "s": seconds},
            )
