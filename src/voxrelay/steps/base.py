"""The contract between the worker's step runner and the steps it runs (Task 2.3).

A step is a plain function `StepContext -> StepResult`. The runner owns everything around it:
claiming, the lease heartbeat, error classification and the one fenced transaction that stores the
step's output and moves the job on. The step only does its work and says how to store the result.

- `StepContext.tx()` is the only way a step touches the database: a transaction bound to the
  lease's tenant (`tenant_tx` on the worker's own connection), so row-level security scopes every
  statement to the tenant of the job and a step cannot read or write another tenant's rows. Read a
  step's inputs inside it. `StepContext.conn` is that autocommit connection, exposed for the
  runner and its tests: a step must not run statements on it directly or leave a transaction
  open on it. Network calls happen outside any transaction.
- `StepContext.check_lease` raises `LeaseLost` once the heartbeat saw the job taken over; a long
  step calls it between units of work and stops early. The fenced write rejects a stale result
  either way.
- `StepResult.persist` runs inside the fenced transaction, after the fence (`advance`) has
  succeeded: the step's output, the new job step and the `ok` event commit together or not at all.
  An exception from it rolls everything back and is classified like any other failure.
- A step raises a `StepError` subclass (`voxrelay.queue.errors`) for a failure it understands; any
  other exception is stored as transient `unexpected_error` with only its type name.
"""

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.db.tenancy import tenant_tx
from voxrelay.pii.lang import (
    LANGUAGE_UNSUPPORTED,
    LANGUAGE_UNSUPPORTED_MESSAGE,
    LanguagePack,
    UnsupportedLanguage,
    pack_for,
)
from voxrelay.queue.errors import PermanentError
from voxrelay.queue.model import Lease, Step


def _no_output(tx: Connection[TupleRow]) -> None:
    """The default `persist`: the step has no output of its own to store."""


@dataclass(frozen=True)
class StepContext:
    """What a step may use: its lease, the worker's connection and the lease check."""

    lease: Lease
    conn: Connection[TupleRow]
    check_lease: Callable[[], None]

    def tx(self) -> AbstractContextManager[Connection[TupleRow]]:
        """A transaction scoped to the lease's tenant: commits on success, rolls back on error."""
        return tenant_tx(self.conn, self.lease.tenant_id)


@dataclass(frozen=True)
class StepResult:
    """What a finished step hands back: how to store its output inside the fenced transaction."""

    persist: Callable[[Connection[TupleRow]], None] = _no_output


StepHandler = Callable[[StepContext], StepResult]
Registry = Mapping[Step, StepHandler]


def require_pack(language: str) -> LanguagePack:
    """The language pack of a stored language tag; `permanent` `language_unsupported` if none.

    Every step that works on a recording's text calls this before any provider call: a language
    no pack serves can never be masked, so it fails once, visibly, and spends nothing. The error
    carries neither the value nor a cause.
    """
    try:
        return pack_for(language)
    except UnsupportedLanguage:
        pass
    raise PermanentError(LANGUAGE_UNSUPPORTED, LANGUAGE_UNSUPPORTED_MESSAGE)
