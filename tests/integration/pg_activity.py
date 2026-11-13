"""Task 2.4: what the server says about the runtime role's sessions (`pg_stat_activity`).

Read through an ADMIN connection (it sees every session and its last query). The kill tests use
these to pick the moment to signal a worker: not while one of its backends is idle in a
transaction (it would hold the job's row lock), and not before it has polled the queue once.
"""

import signal
import time
from typing import Final, Protocol

from tests.integration.sqlutil import Conn, scalar

FREEZE_TRIES: Final = 10
RESUME_PAUSE_S: Final = 0.3

# `%%`: a literal percent sign in a query that also takes parameters.
_IN_TRANSACTION: Final = (
    "SELECT count(*) FROM pg_stat_activity WHERE datname = %s AND usename = 'voxrelay_app'"
    " AND state LIKE 'idle in transaction%%'"
)
# An idle backend's `query` is the last statement it ran: the claim, once a worker has polled.
_POLLED: Final = (
    "SELECT count(*) FROM pg_stat_activity WHERE datname = %s AND usename = 'voxrelay_app'"
    " AND state = 'idle' AND query LIKE '%%claim_next_job%%'"
)


def idle_in_transaction_count(admin: Conn, database: str) -> int:
    """How many `voxrelay_app` backends of `database` are idle inside an open transaction."""
    return int(scalar(admin, _IN_TRANSACTION, (database,)))


def claim_polls_seen(admin: Conn, database: str) -> int:
    """How many idle `voxrelay_app` backends of `database` last ran `claim_next_job`."""
    return int(scalar(admin, _POLLED, (database,)))


class _Signalable(Protocol):
    def send(self, signum: signal.Signals) -> None: ...


def freeze_outside_a_transaction(
    child: _Signalable,
    admin: Conn,
    database: str,
    *,
    tries: int = FREEZE_TRIES,
    pause_s: float = RESUME_PAUSE_S,
) -> None:
    """SIGSTOP `child` at a moment when none of its backends is idle in a transaction.

    A backend idle in a transaction holds its locks: a worker frozen between a heartbeat's
    `UPDATE` and its `COMMIT` would keep the job's row lock and `SKIP LOCKED` would pass the job
    by until the role's idle timeout (30 s) ends the session, far longer than a test waits. A
    stop that lands there is undone (SIGCONT, a short pause so the transaction can finish) and
    tried again, at most `tries` times; then `AssertionError`.
    """
    for _ in range(tries):
        child.send(signal.SIGSTOP)
        if idle_in_transaction_count(admin, database) == 0:
            return
        child.send(signal.SIGCONT)
        time.sleep(pause_s)
    raise AssertionError(f"could not freeze the worker outside a transaction in {tries} tries")
