"""Task 2.3: pure status rendering (text table and JSON), built from in-memory rows."""

import json
from datetime import UTC, datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from voxrelay.queue.jobs import JobStatus
from voxrelay.queue.model import ErrorClass, JobState, Step
from voxrelay.queue.render import STATUS_COLUMNS, format_time, render_status, status_json

NEXT_ROW = datetime(2027, 3, 16, 9, 0, tzinfo=UTC)
LEASE_ROW = datetime(2027, 3, 16, 12, 0, 30, tzinfo=UTC)
UPDATED = datetime(2027, 3, 16, 9, 1, tzinfo=UTC)
SUMMARY = "total=7 queued=1 running=1 retry_wait=2 failed=1 done=1 no_job=1"


def _row(
    external_id: str,
    step: Step | None,
    state: JobState | None,
    **fields: object,
) -> JobStatus:
    base: dict[str, object] = {
        "external_id": external_id,
        "recording_id": uuid4(),
        "job_id": uuid4() if state is not None else None,
        "step": step,
        "state": state,
        "attempts": 0,
        "rate_limited_waits": 0,
        "last_error_class": None,
        "last_error_code": None,
        "next_run_at": None,
        "lease_until": None,
        "locked_by": None,
        "updated_at": UPDATED if state is not None else None,
    }
    return JobStatus(**{**base, **fields})  # type: ignore[arg-type]


def _fixture_rows() -> list[JobStatus]:
    return [
        _row("call_001", Step.TRANSCRIBE, JobState.QUEUED, next_run_at=NEXT_ROW),
        _row(
            "call_002",
            Step.MASK,
            JobState.RETRY_WAIT,
            attempts=2,
            last_error_class=ErrorClass.TRANSIENT,
            last_error_code="http_500",
            next_run_at=datetime(2027, 3, 16, 12, 0, tzinfo=UTC),
        ),
        _row(
            "call_003",
            Step.CRM_SYNC,
            JobState.FAILED,
            attempts=3,
            rate_limited_waits=2,
            last_error_class=ErrorClass.PERMANENT,
            last_error_code="http_422",
            next_run_at=NEXT_ROW,  # set, but a failed job has no next run to show
        ),
        _row("call_004", Step.DONE, JobState.DONE),
        _row(
            "call_005",
            Step.EXTRACT,
            JobState.RUNNING,
            attempts=1,
            locked_by="w-1",
            lease_until=LEASE_ROW,
            next_run_at=NEXT_ROW,  # a running job shows its lease, not this
        ),
        _row("call_006", None, None),
        _row(
            "call_007",
            Step.TRANSCRIBE,
            JobState.RETRY_WAIT,
            rate_limited_waits=4,
            last_error_class=ErrorClass.RATE_LIMITED,
            last_error_code="http_429",
            next_run_at=datetime(2027, 3, 16, 12, 5, tzinfo=UTC),
        ),
    ]


def test_render_status_rows_and_summary() -> None:
    lines = render_status(_fixture_rows()).splitlines()

    assert lines[0].split() == list(STATUS_COLUMNS)
    assert [line.split() for line in lines[1:-1]] == [
        "call_001 transcribe queued 0 0 - 2027-03-16T12:00:00+03:00 -".split(),
        "call_002 mask retry_wait 2 0 transient:http_500 2027-03-16T15:00:00+03:00 -".split(),
        "call_003 crm_sync failed 3 2 permanent:http_422 - -".split(),
        "call_004 done done 0 0 - - -".split(),
        "call_005 extract running 1 0 - 2027-03-16T15:00:30+03:00 w-1".split(),
        "call_006 - no_job 0 0 - - -".split(),
        (
            "call_007 transcribe retry_wait 0 4 rate_limited:http_429 2027-03-16T15:05:00+03:00 -"
        ).split(),
    ]
    assert lines[-1].split() == SUMMARY.split()


def test_status_columns() -> None:
    assert STATUS_COLUMNS == (
        "RECORDING",
        "STEP",
        "STATE",
        "ATTEMPTS",
        "RL_WAITS",
        "LAST_ERROR",
        "NEXT_RUN_OR_LEASE",
        "WORKER",
    )


def test_summary_is_in_canonical_order_and_omits_zero_counts() -> None:
    rows = [_row("call_002", Step.DONE, JobState.DONE), _row("call_001", None, None)]

    assert render_status(rows).splitlines()[-1].split() == ["total=2", "done=1", "no_job=1"]


def test_empty_list_renders_header_and_zero_total() -> None:
    lines = render_status([]).splitlines()

    assert [line.split() for line in lines] == [list(STATUS_COLUMNS), ["total=0"]]


def test_render_status_honours_the_time_zone() -> None:
    row = _row("call_001", Step.TRANSCRIBE, JobState.QUEUED, next_run_at=NEXT_ROW)

    text = render_status([row], ZoneInfo("UTC"))

    assert "2027-03-16T09:00:00+00:00" in text


def test_format_time() -> None:
    assert format_time(datetime(2027, 3, 16, 9, tzinfo=UTC)) == "2027-03-16T12:00:00+03:00"
    assert format_time(datetime(2027, 3, 16, 9, 0, 0, 999999, tzinfo=UTC)) == (
        "2027-03-16T12:00:00+03:00"
    )
    assert format_time(None) == "-"
    with pytest.raises(ValueError):
        format_time(datetime(2027, 3, 16, 9))


def test_status_json_shape() -> None:
    data = json.loads(status_json(_fixture_rows()))

    assert [entry["external_id"] for entry in data] == [f"call_00{n}" for n in range(1, 8)]
    assert data[1] == {
        "external_id": "call_002",
        "step": "mask",
        "state": "retry_wait",
        "attempts": 2,
        "rate_limited_waits": 0,
        "last_error_class": "transient",
        "last_error_code": "http_500",
        "next_run_at": "2027-03-16T15:00:00+03:00",
        "lease_until": None,
        "locked_by": None,
        "updated_at": "2027-03-16T12:01:00+03:00",
    }
    assert data[4]["lease_until"] == "2027-03-16T15:00:30+03:00"
    assert data[5]["state"] == "no_job"
    assert data[5]["step"] is None
    assert data[5]["updated_at"] is None
    assert json.loads(status_json([])) == []
