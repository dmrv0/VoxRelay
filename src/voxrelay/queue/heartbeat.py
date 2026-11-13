"""`LeaseKeeper`: keeps a claimed job's lease alive from a background thread while a step runs.

A step (an STT call on a 7-minute recording, say) can outlast the lease. While the `with` block
runs, one daemon thread calls `heartbeat` every `interval_s` on its **own** connection (a psycopg
connection runs one statement at a time, and the worker's connection is busy with the step).

- `LeaseLost` from a heartbeat means another worker took the job: the keeper records it (`lost`,
  `check()`, a `lease.lost` log line) and stops beating. It cannot stop the step; the step polls
  `check()` between units of work, and the fenced write at the end rejects a stale result anyway.
- Any other failure (the connection dropped, the database restarted) is logged as
  `lease.heartbeat_failed` with the exception *type*, the connection is closed and the next tick
  opens a new one. The thread never raises: a dead keeper would silently let the lease expire.
- Logs carry ids, the step and the attempt only: never the lease token or exception text. In
  `lease.heartbeat_failed` the allow-listed `error_class` key holds the exception *type name*
  (`OperationalError`, `LockNotAvailable`, ...), not a queue `ErrorClass`: the keeper does not
  classify, it only reports what broke so an operator can tell a dropped connection from a lock.
"""

import threading
from collections.abc import Callable
from types import TracebackType
from typing import Final, Self

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.logging import get_logger
from voxrelay.queue.claim import (
    DEFAULT_LEASE_SECONDS,
    LeaseLost,
    heartbeat,
    validate_lease_seconds,
)
from voxrelay.queue.model import Lease

DEFAULT_HEARTBEAT_SECONDS: Final = 10.0

log = get_logger(__name__)


class LeaseKeeper:
    """Context manager that heartbeats `lease` every `interval_s` seconds until it exits.

    `connect` is called on `__enter__` (and again after a failed heartbeat) and must return a new
    connection each time; the keeper owns and closes the ones it opens. Construction raises
    `ValueError` unless `lease_seconds` is a valid lease length (the claim's rule) and
    `0 < interval_s < lease_seconds`: a beat must land before the lease runs out. Use one keeper
    per claim.

    Stop the keeper (leave the `with`) **before** the fenced `advance`: `advance` holds the job's
    row lock until its transaction commits, and a beat that queues behind it would only time out
    and be reported as a failed heartbeat.
    """

    def __init__(
        self,
        connect: Callable[[], Connection[TupleRow]],
        lease: Lease,
        *,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        interval_s: float = DEFAULT_HEARTBEAT_SECONDS,
    ) -> None:
        validate_lease_seconds(lease_seconds)
        if not 0 < interval_s < lease_seconds:
            raise ValueError("heartbeat interval must be positive and below the lease")
        self._connect = connect
        self._lease = lease
        self._lease_seconds = lease_seconds
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._lost = threading.Event()
        self._conn: Connection[TupleRow] | None = None
        self._thread = threading.Thread(target=self._run, name="lease-keeper", daemon=True)

    def __enter__(self) -> Self:
        self._conn = self._connect()
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def lost(self) -> bool:
        """True once a heartbeat found the lease taken over."""
        return self._lost.is_set()

    def check(self) -> None:
        """Raise `LeaseLost` if the lease is known to be lost (cheap; call between work units)."""
        if self._lost.is_set():
            raise LeaseLost(self._lease.job_id)

    def _log_fields(self) -> dict[str, str | int]:
        lease = self._lease
        return {
            "job_id": str(lease.job_id),
            "tenant_id": lease.tenant_id,
            "recording_id": str(lease.recording_id),
            "step": lease.step.value,
            "attempt": lease.attempt,
        }

    def _run(self) -> None:
        try:
            while not self._stop.wait(self._interval_s):
                if not self._beat():
                    return
        finally:
            self._drop_connection()

    def _beat(self) -> bool:
        """One heartbeat. `False` once the lease is lost (beating is pointless from then on)."""
        try:
            if self._conn is None:
                self._conn = self._connect()
            heartbeat(self._conn, self._lease, self._lease_seconds)
        except LeaseLost:
            self._lost.set()
            log.warning("lease.lost", extra=self._log_fields())
            return False
        except Exception as exc:  # the thread must survive anything: the type is logged, never text
            log.warning(
                "lease.heartbeat_failed",
                extra={**self._log_fields(), "error_class": type(exc).__name__},
            )
            self._drop_connection()
        return True

    def _drop_connection(self) -> None:
        """Close the keeper's connection, if it has one (closing a broken one is harmless)."""
        conn, self._conn = self._conn, None
        if conn is not None:
            conn.close()
