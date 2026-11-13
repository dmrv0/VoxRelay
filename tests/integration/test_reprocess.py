"""Task 2.3: `cli reprocess` and the reprocess library (R9: resume at the failed step)."""

import json

import pytest

from tests.cli_util import run_cli
from tests.integration.queue_fixtures import (
    count_events,
    job_events,
    job_row,
    seconds_from_now,
)
from tests.integration.sqlutil import Conn
from tests.integration.status_fixture import seed_status_fixture
from voxrelay.queue.claim import claim_next_job
from voxrelay.queue.jobs import JobsError, reprocess, reprocess_all_failed
from voxrelay.queue.model import JobState, Step

pytestmark = pytest.mark.db

EXIT_OK = 0
EXIT_REJECTED = 2
LEASE_S = 30
TWO_FAILED = 2
FAILED_AT_TRANSCRIBE = (
    "UPDATE jobs SET state = 'failed', attempts = 1, last_error_class = 'permanent',"
    " last_error_code = 'auth' WHERE id = %s"
)


def _lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return capsys.readouterr().out.splitlines()


def test_reprocess_resumes_failed_step(
    admin_conn: Conn, app_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    job = seed_status_fixture(admin_conn, parked=True)["call_003"]

    code = run_cli(["reprocess", "demo", "call_003"])

    assert code == EXIT_OK
    assert _lines(capsys) == ["call_003 reprocessed step=crm_sync"]
    row = job_row(admin_conn, job)
    assert (row["state"], row["step"]) == ("queued", "crm_sync")
    assert (row["attempts"], row["rate_limited_waits"]) == (0, 0)
    assert seconds_from_now(admin_conn, job, "next_run_at") <= 0
    assert row["last_error_code"] == "http_422"  # kept: status shows why it had failed
    (event,) = job_events(admin_conn, job)
    assert (event["outcome"], event["attempt"], event["step"]) == ("reprocess", 0, "crm_sync")
    lease = claim_next_job(app_conn, "w-1", LEASE_S)
    assert lease is not None
    assert (lease.job_id, lease.step, lease.attempt) == (job, Step.CRM_SYNC, 1)


def test_reprocess_rejects_non_failed(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)
    before = {key: job_row(admin_conn, job_id) for key, job_id in ids.items()}

    code = run_cli(
        ["reprocess", "demo", "call_001", "call_004", "call_005", "call_006", "call_999"]
    )

    assert code == EXIT_REJECTED
    assert _lines(capsys) == [
        "call_001 rejected not_failed state=queued",
        "call_004 rejected not_failed state=done",
        "call_005 rejected not_failed state=running",
        "call_006 rejected no_job",
        "call_999 rejected unknown_recording",
    ]
    assert {key: job_row(admin_conn, job_id) for key, job_id in ids.items()} == before
    assert all(count_events(admin_conn, job_id, "reprocess") == 0 for job_id in ids.values())


def test_reprocess_partial_batch(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)

    code = run_cli(["reprocess", "demo", "call_003", "call_004"])

    assert code == EXIT_REJECTED
    assert _lines(capsys) == [
        "call_003 reprocessed step=crm_sync",
        "call_004 rejected not_failed state=done",
    ]
    assert job_row(admin_conn, ids["call_003"])["state"] == "queued"
    assert job_row(admin_conn, ids["call_004"])["state"] == "done"


def test_reprocess_all_failed(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)
    admin_conn.execute(FAILED_AT_TRANSCRIBE, (ids["call_007"],))

    code = run_cli(["reprocess", "demo", "--all-failed"])

    assert code == EXIT_OK
    assert sorted(_lines(capsys)) == [
        "call_003 reprocessed step=crm_sync",
        "call_007 reprocessed step=transcribe",
    ]
    assert job_row(admin_conn, ids["call_003"])["state"] == "queued"
    assert job_row(admin_conn, ids["call_007"])["state"] == "queued"
    assert job_row(admin_conn, ids["acme:call_001"])["state"] == "failed"

    assert run_cli(["reprocess", "demo", "--all-failed"]) == EXIT_OK
    assert _lines(capsys) == ["no failed jobs"]


def test_reprocess_is_tenant_scoped(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)
    admin_conn.execute("UPDATE jobs SET state = 'failed' WHERE id = %s", (ids["call_001"],))

    code = run_cli(["reprocess", "acme", "call_001"])

    assert code == EXIT_OK
    assert _lines(capsys) == ["call_001 reprocessed step=mask"]
    assert job_row(admin_conn, ids["acme:call_001"])["state"] == "queued"
    assert job_row(admin_conn, ids["call_001"])["state"] == "failed"


@pytest.mark.parametrize(
    "argv", [["reprocess", "demo"], ["reprocess", "demo", "call_001", "--all-failed"]]
)
def test_reprocess_cli_usage(
    cli_env: str, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    assert run_cli(argv) == EXIT_REJECTED
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("tenant", "code"), [("ghost", "unknown_tenant"), ("ACME", "invalid_tenant")]
)
def test_reprocess_rejects_bad_tenant(
    cli_env: str, capsys: pytest.CaptureFixture[str], tenant: str, code: str
) -> None:
    assert run_cli(["reprocess", tenant, "call_001"]) == EXIT_REJECTED

    captured = capsys.readouterr()
    assert captured.out == ""
    events = [json.loads(line) for line in captured.err.splitlines() if line.startswith("{")]
    assert events[-1]["event"] == "cli.rejected"
    assert events[-1]["error_code"] == code
    assert run_cli(["reprocess", tenant, "--all-failed"]) == EXIT_REJECTED


def test_reprocess_library_reports_each_id_in_input_order(admin_conn: Conn, app_conn: Conn) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)

    results = reprocess(app_conn, "demo", ["call_999", "call_004", "call_003", "call_006"])

    assert [result.external_id for result in results] == [
        "call_999",
        "call_004",
        "call_003",
        "call_006",
    ]
    assert [result.reprocessed for result in results] == [False, False, True, False]
    assert [result.reason for result in results] == [
        "unknown_recording",
        "not_failed",
        None,
        "no_job",
    ]
    assert results[1].state is JobState.DONE
    assert results[2].step is Step.CRM_SYNC
    assert results[0].state is None
    assert results[3].state is None
    assert job_row(admin_conn, ids["call_003"])["state"] == "queued"


def test_reprocess_all_failed_library(admin_conn: Conn, app_conn: Conn) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)
    admin_conn.execute(FAILED_AT_TRANSCRIBE, (ids["call_007"],))

    results = reprocess_all_failed(app_conn, "demo")

    assert sorted((r.external_id, r.step) for r in results) == [
        ("call_003", Step.CRM_SYNC),
        ("call_007", Step.TRANSCRIBE),
    ]
    assert all(r.reprocessed and r.reason is None for r in results)
    assert len(results) == TWO_FAILED
    assert reprocess_all_failed(app_conn, "demo") == []
    assert count_events(admin_conn, ids["call_003"], "reprocess") == 1


@pytest.mark.parametrize(
    ("tenant", "code"), [("ghost", "unknown_tenant"), ("ACME", "invalid_tenant")]
)
def test_reprocess_library_rejects_bad_tenants(app_conn: Conn, tenant: str, code: str) -> None:
    with pytest.raises(JobsError) as by_id:
        reprocess(app_conn, tenant, ["call_001"])
    with pytest.raises(JobsError) as all_failed:
        reprocess_all_failed(app_conn, tenant)

    assert by_id.value.code == code
    assert all_failed.value.code == code
