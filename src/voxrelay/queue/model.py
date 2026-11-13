"""Pure queue model: step order, the enums that mirror the database labels, `JobError`, `Lease`.

No I/O here. Every enum value is exactly the label of the matching Postgres enum type in
`migrations/0004_jobs.sql` (a test compares them), and they are `StrEnum`s so psycopg binds them
as plain text labels. `JobError` is what a failed step is reduced to before it is stored or
logged: a constant identifier, a short message built from constants, an optional retry hint.
Nothing a step produced (transcript text, provider error text) ever goes into one.
"""

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Final
from uuid import UUID


class Step(StrEnum):
    """Pipeline steps in order; `DONE` is the terminal marker, not a unit of work."""

    TRANSCRIBE = "transcribe"
    MASK = "mask"
    EXTRACT = "extract"
    CRM_SYNC = "crm_sync"
    DONE = "done"


class JobState(StrEnum):
    """Where a job is within its current step."""

    QUEUED = "queued"
    RUNNING = "running"
    RETRY_WAIT = "retry_wait"
    FAILED = "failed"
    DONE = "done"


class ErrorClass(StrEnum):
    """How a failure is handled (decided by the pure classifier in a later task)."""

    TRANSIENT = "transient"
    RATE_LIMITED = "rate_limited"
    AMBIGUOUS = "ambiguous"
    PERMANENT = "permanent"


class Outcome(StrEnum):
    """What one attempt ended in, as recorded in `job_events`."""

    OK = "ok"
    TRANSIENT = "transient"
    RATE_LIMITED = "rate_limited"
    PERMANENT = "permanent"
    AMBIGUOUS = "ambiguous"
    LEASE_LOST = "lease_lost"
    REPROCESS = "reprocess"


WORK_STEPS: Final[tuple[Step, ...]] = (Step.TRANSCRIBE, Step.MASK, Step.EXTRACT, Step.CRM_SYNC)
_NEXT: Final[dict[Step, Step]] = dict(zip(WORK_STEPS, (*WORK_STEPS[1:], Step.DONE), strict=True))

# `\Z`, not `$`: Python's `$` also matches before a trailing newline.
ERROR_CODE_RE: Final = re.compile(r"^[a-z0-9_]{1,64}\Z")
MAX_MESSAGE_CHARS: Final = 200
# A retry is never scheduled further out than a day (a quota that resets daily needs no more),
# which also keeps an absurd provider hint from overflowing the database's interval type. Lives
# here, next to the other pure limits, so the retry policy can enforce it without importing the
# database layer; `schedule_retry` rejects anything above it.
MAX_DELAY_S: Final = 86_400.0


def next_step(step: Step) -> Step:
    """The step after `step`; `Step.DONE` has none (`ValueError`)."""
    try:
        return _NEXT[step]
    except KeyError:
        raise ValueError("no step after done") from None


@dataclass(frozen=True)
class JobError:
    """A classified failure. Raises `ValueError` (never echoing a value) if any field is invalid.

    `code` is an identifier (`ERROR_CODE_RE`), `message` is at most 200 characters and must be
    built from constants, `retry_after_s` is a finite, non-negative hint from the provider.
    """

    error_class: ErrorClass
    code: str
    message: str = ""
    retry_after_s: float | None = None

    def __post_init__(self) -> None:
        if ERROR_CODE_RE.match(self.code) is None:
            raise ValueError("invalid error code")
        if len(self.message) > MAX_MESSAGE_CHARS:
            raise ValueError("error message too long")
        if self.retry_after_s is not None and not (
            math.isfinite(self.retry_after_s) and self.retry_after_s >= 0
        ):
            raise ValueError("invalid retry_after_s")


@dataclass(frozen=True)
class Lease:
    """What a worker holds after a claim. The token is secret: it is left out of `repr`."""

    job_id: UUID
    tenant_id: str
    recording_id: UUID
    step: Step
    attempt: int
    rate_limited_waits: int
    token: UUID = field(repr=False)
    until: datetime
    worker_id: str
