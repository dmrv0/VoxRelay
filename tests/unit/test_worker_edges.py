"""Task 2.3 (builder's additions): worker config edge values, the registry, render edges."""

import base64
import math
from datetime import UTC, datetime
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from pydantic import SecretStr

from voxrelay.config import ConfigError, Settings
from voxrelay.queue.jobs import JobStatus
from voxrelay.queue.model import ErrorClass, JobState, Step
from voxrelay.queue.render import render_status
from voxrelay.queue.worker import WorkerConfig
from voxrelay.steps import build_registry
from voxrelay.steps.base import StepResult

NOW = datetime(2027, 3, 16, 9, 0, tzinfo=UTC)


def _row(state: JobState | None, **fields: object) -> JobStatus:
    base: dict[str, object] = {
        "external_id": "call_001",
        "recording_id": uuid4(),
        "job_id": uuid4(),
        "step": Step.TRANSCRIBE,
        "state": state,
        "attempts": 0,
        "rate_limited_waits": 0,
        "last_error_class": None,
        "last_error_code": None,
        "next_run_at": None,
        "lease_until": None,
        "locked_by": None,
        "updated_at": None,
    }
    return JobStatus(**{**base, **fields})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"poll_seconds": math.nan},
        {"poll_seconds": math.inf},
        {"poll_seconds": -1.0},
        {"heartbeat_seconds": math.nan},
        {"heartbeat_seconds": -0.5},
        {"lease_seconds": True},
        {"lease_seconds": 1.5},
    ],
)
def test_unusable_numbers_are_rejected(kwargs: dict[str, object]) -> None:
    params: dict[str, object] = {"worker_id": "w-1", **kwargs}
    with pytest.raises(ValueError):
        WorkerConfig(**params)  # type: ignore[arg-type]


def test_config_error_messages_never_echo_the_value() -> None:
    with pytest.raises(ValueError) as excinfo:
        WorkerConfig("secret id with spaces")

    assert "secret" not in str(excinfo.value)


def test_default_provider_needs_the_transcript_key(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ConfigError, match="TRANSCRIPT_KEY"):
        build_registry(Settings())


def test_default_registry_has_every_working_step(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    key = SecretStr(base64.b64encode(bytes(range(32))).decode())

    assert set(build_registry(Settings(transcript_key=key))) == {
        Step.TRANSCRIBE,
        Step.MASK,
        Step.EXTRACT,
        Step.CRM_SYNC,
    }


def test_default_step_result_persists_nothing() -> None:
    tx = MagicMock()

    StepResult().persist(tx)

    assert tx.mock_calls == []


def test_waiting_and_running_rows_without_a_time_show_a_dash() -> None:
    rows = [
        _row(JobState.QUEUED, external_id="call_001"),
        _row(JobState.RUNNING, external_id="call_002", locked_by="w-1"),
        _row(JobState.RETRY_WAIT, external_id="call_003"),
    ]

    lines = render_status(rows).splitlines()

    assert [line.split() for line in lines[1:-1]] == [
        "call_001 transcribe queued 0 0 - - -".split(),
        "call_002 transcribe running 0 0 - - w-1".split(),
        "call_003 transcribe retry_wait 0 0 - - -".split(),
    ]


def test_a_class_without_a_code_shows_no_error() -> None:
    row = _row(JobState.FAILED, last_error_class=ErrorClass.PERMANENT, last_error_code=None)

    assert render_status([row]).splitlines()[1].split() == (
        "call_001 transcribe failed 0 0 - - -".split()
    )


def test_columns_line_up_for_long_values() -> None:
    long_id = "recording_with_a_rather_long_external_id"
    lines = render_status([_row(JobState.DONE, external_id=long_id, step=Step.DONE)]).splitlines()

    assert lines[0].index("STEP") == lines[1].index("done") == len(long_id) + 2
