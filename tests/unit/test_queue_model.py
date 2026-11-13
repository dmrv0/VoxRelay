"""Task 2.1: the pure queue model (step order, enums that mirror the DB labels, JobError, Lease)."""

import dataclasses
import math
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from voxrelay.queue.model import (
    ERROR_CODE_RE,
    MAX_MESSAGE_CHARS,
    WORK_STEPS,
    ErrorClass,
    JobError,
    JobState,
    Lease,
    Outcome,
    Step,
    next_step,
)

MAX_CODE_CHARS = 64
MESSAGE_LIMIT = 200
RETRY_AFTER_S = 7.5
SECOND_TRY = 2


def test_next_step_order() -> None:
    assert next_step(Step.TRANSCRIBE) is Step.MASK
    assert next_step(Step.MASK) is Step.EXTRACT
    assert next_step(Step.EXTRACT) is Step.CRM_SYNC
    assert next_step(Step.CRM_SYNC) is Step.DONE
    assert WORK_STEPS == (Step.TRANSCRIBE, Step.MASK, Step.EXTRACT, Step.CRM_SYNC)
    with pytest.raises(ValueError):
        next_step(Step.DONE)


def test_enum_values_match_db_labels() -> None:
    assert [s.value for s in Step] == ["transcribe", "mask", "extract", "crm_sync", "done"]
    assert [s.value for s in JobState] == ["queued", "running", "retry_wait", "failed", "done"]
    assert [s.value for s in ErrorClass] == ["transient", "rate_limited", "ambiguous", "permanent"]
    assert [s.value for s in Outcome] == [
        "ok",
        "transient",
        "rate_limited",
        "permanent",
        "ambiguous",
        "lease_lost",
        "reprocess",
    ]


def test_enums_are_strings_so_they_bind_as_db_labels() -> None:
    # mypy's strict_equality sees two different literal types here; at runtime they must be equal.
    assert Step.CRM_SYNC == "crm_sync"  # type: ignore[comparison-overlap]
    assert JobState.RETRY_WAIT == "retry_wait"  # type: ignore[comparison-overlap]
    assert ErrorClass.RATE_LIMITED == "rate_limited"  # type: ignore[comparison-overlap]
    assert Outcome.LEASE_LOST == "lease_lost"  # type: ignore[comparison-overlap]
    assert Step("mask") is Step.MASK
    assert JobState("failed") is JobState.FAILED


@pytest.mark.parametrize("code", ["HTTP 500", "", "a" * (MAX_CODE_CHARS + 1), "http_500\n", "Http"])
def test_job_error_rejects_bad_codes(code: str) -> None:
    with pytest.raises(ValueError):
        JobError(ErrorClass.TRANSIENT, code)


@pytest.mark.parametrize("retry_after", [-1.0, math.nan, math.inf, -math.inf])
def test_job_error_rejects_bad_retry_after(retry_after: float) -> None:
    with pytest.raises(ValueError):
        JobError(ErrorClass.RATE_LIMITED, "http_429", retry_after_s=retry_after)


def test_job_error_validation() -> None:
    with pytest.raises(ValueError):
        JobError(ErrorClass.TRANSIENT, "http_500", "x" * (MESSAGE_LIMIT + 1))

    plain = JobError(ErrorClass.TRANSIENT, "http_500")
    assert (plain.error_class, plain.code, plain.message, plain.retry_after_s) == (
        ErrorClass.TRANSIENT,
        "http_500",
        "",
        None,
    )
    edge = JobError(
        ErrorClass.RATE_LIMITED, "a" * MAX_CODE_CHARS, "m" * MESSAGE_LIMIT, retry_after_s=0.0
    )
    assert len(edge.code) == MAX_CODE_CHARS
    assert len(edge.message) == MESSAGE_LIMIT
    assert edge.retry_after_s == 0.0
    assert MAX_MESSAGE_CHARS == MESSAGE_LIMIT
    assert ERROR_CODE_RE.match("audio_truncated")
    assert ERROR_CODE_RE.match("http_500\n") is None


def test_job_error_is_frozen_and_comparable() -> None:
    error = JobError(ErrorClass.AMBIGUOUS, "read_timeout", "transport read_timeout", RETRY_AFTER_S)

    assert error == JobError(
        ErrorClass.AMBIGUOUS, "read_timeout", "transport read_timeout", RETRY_AFTER_S
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        error.code = "other"  # type: ignore[misc]


def test_lease_is_a_frozen_value() -> None:
    lease = Lease(
        job_id=uuid4(),
        tenant_id="demo",
        recording_id=uuid4(),
        step=Step.MASK,
        attempt=1,
        rate_limited_waits=0,
        token=uuid4(),
        until=datetime.now(UTC),
        worker_id="w-1",
    )

    with pytest.raises(dataclasses.FrozenInstanceError):
        lease.attempt = SECOND_TRY  # type: ignore[misc]
    assert dataclasses.replace(lease, attempt=SECOND_TRY).attempt == SECOND_TRY
