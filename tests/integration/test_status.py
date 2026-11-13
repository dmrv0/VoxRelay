"""Task 2.3: `cli status` and `job_status` (R7: step, attempts, error, next run, no-job rows)."""

import json
from datetime import UTC, datetime

import pytest

from tests.cli_util import run_cli
from tests.integration.sqlutil import Conn
from tests.integration.status_fixture import STATUS_MESSAGE, seed_status_fixture
from voxrelay.queue.jobs import JobsError, JobStatus, job_status
from voxrelay.queue.model import ErrorClass, JobState, Step
from voxrelay.queue.render import STATUS_COLUMNS

pytestmark = pytest.mark.db

EXIT_OK = 0
EXIT_REJECTED = 2
VOXRELAY_ROWS = 7
LEASE_UNTIL = datetime(2027, 3, 16, 12, 0, 30, tzinfo=UTC)
EXPECTED_ROWS = [
    "call_001 transcribe queued 0 0 - 2027-03-16T12:00:00+03:00 -",
    "call_002 mask retry_wait 2 0 transient:http_500 2027-03-16T15:00:00+03:00 -",
    "call_003 crm_sync failed 3 2 permanent:http_422 - -",
    "call_004 done done 0 0 - - -",
    "call_005 extract running 1 0 - 2027-03-16T15:00:30+03:00 w-1",
    "call_006 - no_job 0 0 - - -",
    "call_007 transcribe retry_wait 0 4 rate_limited:http_429 2027-03-16T15:05:00+03:00 -",
]
SUMMARY = "total=7 queued=1 running=1 retry_wait=2 failed=1 done=1 no_job=1"
JSON_KEYS = {
    "external_id",
    "step",
    "state",
    "attempts",
    "rate_limited_waits",
    "last_error_class",
    "last_error_code",
    "next_run_at",
    "lease_until",
    "locked_by",
    "updated_at",
}


def test_status_shows_step_attempts_error_next_run(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    seed_status_fixture(admin_conn)

    code = run_cli(["status", "demo"])

    out = capsys.readouterr().out
    lines = out.splitlines()
    assert code == EXIT_OK
    assert lines[0].split() == list(STATUS_COLUMNS)
    assert [line.split() for line in lines[1:-1]] == [row.split() for row in EXPECTED_ROWS]
    assert lines[-1].split() == SUMMARY.split()
    assert len(lines) == VOXRELAY_ROWS + 2  # acme's failed call_001 (mask) is not in this list
    assert STATUS_MESSAGE not in out


def test_status_json(admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]) -> None:
    seed_status_fixture(admin_conn)

    code = run_cli(["status", "demo", "--json"])

    out = capsys.readouterr().out
    data = json.loads(out)
    by_id = {entry["external_id"]: entry for entry in data}
    assert code == EXIT_OK
    assert [entry["external_id"] for entry in data] == [f"call_00{n}" for n in range(1, 8)]
    assert all(set(entry) == JSON_KEYS for entry in data)
    # updated_at is the database clock: only its zone is checked, below
    assert by_id["call_002"] | {"updated_at": None} == {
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
        "updated_at": None,
    }
    assert by_id["call_002"]["updated_at"].endswith("+03:00")
    assert by_id["call_006"]["state"] == "no_job"
    assert by_id["call_006"]["step"] is None
    assert by_id["call_006"]["attempts"] == 0
    assert by_id["call_005"]["lease_until"] == "2027-03-16T15:00:30+03:00"
    assert by_id["call_005"]["locked_by"] == "w-1"
    assert STATUS_MESSAGE not in out


def test_status_filters_by_external_id(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    seed_status_fixture(admin_conn)

    code = run_cli(["status", "demo", "call_002"])

    lines = capsys.readouterr().out.splitlines()
    assert code == EXIT_OK
    assert [line.split() for line in lines[1:]] == [
        EXPECTED_ROWS[1].split(),
        "total=1 retry_wait=1".split(),
    ]


def test_status_is_tenant_scoped(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    seed_status_fixture(admin_conn)

    code = run_cli(["status", "acme"])

    lines = capsys.readouterr().out.splitlines()
    assert code == EXIT_OK
    assert [line.split() for line in lines[1:]] == [
        "call_001 mask failed 0 0 permanent:http_422 - -".split(),
        "total=1 failed=1".split(),
    ]


@pytest.mark.parametrize(
    ("tenant", "code"), [("ghost", "unknown_tenant"), ("ACME", "invalid_tenant")]
)
def test_status_rejects_bad_tenant(
    cli_env: str, capsys: pytest.CaptureFixture[str], tenant: str, code: str
) -> None:
    assert run_cli(["status", tenant]) == EXIT_REJECTED

    captured = capsys.readouterr()
    assert captured.out == ""
    events = [json.loads(line) for line in captured.err.splitlines() if line.startswith("{")]
    assert events[-1]["event"] == "cli.rejected"
    assert events[-1]["error_code"] == code


def _by_id(rows: list[JobStatus]) -> dict[str, JobStatus]:
    return {row.external_id: row for row in rows}


def test_job_status_returns_typed_rows(admin_conn: Conn, app_conn: Conn) -> None:
    ids = seed_status_fixture(admin_conn)

    rows = job_status(app_conn, "demo")

    by_id = _by_id(rows)
    assert [row.external_id for row in rows] == [f"call_00{n}" for n in range(1, 8)]
    retry = by_id["call_002"]
    assert (retry.job_id, retry.step, retry.state) == (
        ids["call_002"],
        Step.MASK,
        JobState.RETRY_WAIT,
    )
    assert (retry.attempts, retry.rate_limited_waits) == (2, 0)
    assert (retry.last_error_class, retry.last_error_code) == (ErrorClass.TRANSIENT, "http_500")
    running = by_id["call_005"]
    assert (running.locked_by, running.lease_until) == ("w-1", LEASE_UNTIL)
    nothing = by_id["call_006"]
    assert (nothing.job_id, nothing.step, nothing.state) == (None, None, None)
    assert (nothing.attempts, nothing.rate_limited_waits) == (0, 0)
    assert nothing.recording_id is not None


def test_job_status_filters_and_scopes_by_tenant(admin_conn: Conn, app_conn: Conn) -> None:
    seed_status_fixture(admin_conn)

    picked = job_status(app_conn, "demo", ["call_006", "call_002"])
    acme = job_status(app_conn, "acme")

    assert [row.external_id for row in picked] == ["call_002", "call_006"]
    assert [(row.external_id, row.step, row.state) for row in acme] == [
        ("call_001", Step.MASK, JobState.FAILED)
    ]
    assert job_status(app_conn, "demo", ["call_999"]) == []


@pytest.mark.parametrize(
    ("tenant", "code"), [("ghost", "unknown_tenant"), ("ACME", "invalid_tenant")]
)
def test_job_status_rejects_bad_tenants(app_conn: Conn, tenant: str, code: str) -> None:
    with pytest.raises(JobsError) as excinfo:
        job_status(app_conn, tenant)

    assert excinfo.value.code == code
    assert str(excinfo.value).startswith(code)


def test_status_of_an_empty_tenant(cli_env: str, capsys: pytest.CaptureFixture[str]) -> None:
    code = run_cli(["status", "demo"])

    lines = capsys.readouterr().out.splitlines()
    assert code == EXIT_OK
    assert [line.split() for line in lines] == [list(STATUS_COLUMNS), ["total=0"]]
