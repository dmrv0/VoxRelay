"""Task 4.4: `cli reprocess --from-step STEP` rewinds failed or done jobs (the re-mask path)."""

import pytest

from tests.cli_util import run_cli
from tests.integration.queue_fixtures import count_events, job_events, job_row, seconds_from_now
from tests.integration.sqlutil import Conn
from tests.integration.status_fixture import seed_status_fixture
from voxrelay.queue.claim import claim_next_job
from voxrelay.queue.jobs import JobsError, rewind, rewind_all
from voxrelay.queue.model import JobState, Step

pytestmark = pytest.mark.db

EXIT_OK = 0
EXIT_REJECTED = 2
LEASE_S = 30


def _lines(capsys: pytest.CaptureFixture[str]) -> list[str]:
    return capsys.readouterr().out.splitlines()


def test_a_failed_job_is_rewound_to_an_earlier_step(
    admin_conn: Conn, app_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    job = seed_status_fixture(admin_conn, parked=True)["call_003"]  # failed at crm_sync

    code = run_cli(["reprocess", "demo", "--from-step", "mask", "call_003"])

    assert code == EXIT_OK
    assert _lines(capsys) == ["call_003 reprocessed step=mask"]
    row = job_row(admin_conn, job)
    assert (row["state"], row["step"]) == ("queued", "mask")
    assert (row["attempts"], row["rate_limited_waits"]) == (0, 0)
    assert (row["locked_by"], row["lease_until"]) == (None, None)
    assert seconds_from_now(admin_conn, job, "next_run_at") <= 0
    (event,) = job_events(admin_conn, job)
    assert (event["outcome"], event["attempt"], event["step"]) == ("reprocess", 0, "mask")
    lease = claim_next_job(app_conn, "w-1", LEASE_S)
    assert lease is not None
    assert (lease.job_id, lease.step, lease.attempt) == (job, Step.MASK, 1)


def test_a_done_job_is_processed_again_from_the_step(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    job = seed_status_fixture(admin_conn, parked=True)["call_004"]  # done

    assert run_cli(["reprocess", "demo", "--from-step", "extract", "call_004"]) == EXIT_OK

    assert _lines(capsys) == ["call_004 reprocessed step=extract"]
    row = job_row(admin_conn, job)
    assert (row["state"], row["step"]) == ("queued", "extract")
    assert count_events(admin_conn, job, "reprocess") == 1


def test_rewind_refuses_jobs_that_cannot_be_rewound_and_changes_nothing(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)
    before = {key: job_row(admin_conn, job_id) for key, job_id in ids.items()}

    code = run_cli(
        [
            "reprocess",
            "demo",
            "--from-step",
            "mask",
            "call_001",  # queued
            "call_002",  # retry_wait
            "call_005",  # running
            "call_006",  # no job
            "call_999",
        ]
    )

    assert code == EXIT_REJECTED
    assert _lines(capsys) == [
        "call_001 rejected not_rewindable state=queued",
        "call_002 rejected not_rewindable state=retry_wait",
        "call_005 rejected not_rewindable state=running",
        "call_006 rejected no_job",
        "call_999 rejected unknown_recording",
    ]
    assert {key: job_row(admin_conn, job_id) for key, job_id in ids.items()} == before
    assert all(count_events(admin_conn, job_id, "reprocess") == 0 for job_id in ids.values())


def test_a_failed_job_cannot_be_rewound_to_a_step_it_never_reached(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)  # acme call_001 failed at mask

    code = run_cli(["reprocess", "acme", "--from-step", "extract", "call_001"])

    assert code == EXIT_REJECTED
    assert _lines(capsys) == ["call_001 rejected not_rewindable state=failed"]
    assert job_row(admin_conn, ids["acme:call_001"])["state"] == "failed"
    assert job_row(admin_conn, ids["acme:call_001"])["step"] == "mask"


def test_rewind_all_takes_every_failed_or_done_job_of_the_tenant_only(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)

    assert run_cli(["reprocess", "demo", "--from-step", "mask", "--all"]) == EXIT_OK

    assert _lines(capsys) == [
        "call_003 reprocessed step=mask",
        "call_004 reprocessed step=mask",
    ]
    for key in ("call_003", "call_004"):
        assert (job_row(admin_conn, ids[key])["state"], job_row(admin_conn, ids[key])["step"]) == (
            "queued",
            "mask",
        )
    for key in ("call_001", "call_002", "call_005", "call_007", "acme:call_001"):
        assert count_events(admin_conn, ids[key], "reprocess") == 0
    assert job_row(admin_conn, ids["acme:call_001"])["state"] == "failed"

    assert run_cli(["reprocess", "demo", "--from-step", "mask", "--all"]) == EXIT_OK
    assert _lines(capsys) == ["no matching jobs"]


def test_rewind_library_reports_each_id_in_input_order(admin_conn: Conn, app_conn: Conn) -> None:
    seed_status_fixture(admin_conn, parked=True)

    results = rewind(app_conn, "demo", ["call_999", "call_004", "call_001", "call_003"], Step.MASK)

    assert [r.external_id for r in results] == ["call_999", "call_004", "call_001", "call_003"]
    assert [r.reprocessed for r in results] == [False, True, False, True]
    assert [r.reason for r in results] == ["unknown_recording", None, "not_rewindable", None]
    assert results[2].state is JobState.QUEUED
    assert results[1].step is Step.MASK


def test_rewind_all_library_is_ordered_and_empty_when_nothing_qualifies(
    admin_conn: Conn, app_conn: Conn
) -> None:
    seed_status_fixture(admin_conn, parked=True)

    results = rewind_all(app_conn, "demo", Step.EXTRACT)

    assert [(r.external_id, r.step) for r in results] == [
        ("call_003", Step.EXTRACT),
        ("call_004", Step.EXTRACT),
    ]
    assert rewind_all(app_conn, "demo", Step.EXTRACT) == []


@pytest.mark.parametrize("step", [Step.TRANSCRIBE, Step.DONE])
def test_rewind_library_rejects_steps_that_are_not_valid_targets(
    admin_conn: Conn, app_conn: Conn, step: Step
) -> None:
    ids = seed_status_fixture(admin_conn, parked=True)

    with pytest.raises(JobsError) as excinfo:
        rewind(app_conn, "demo", ["call_003"], step)

    assert excinfo.value.code == "invalid_step"
    assert job_row(admin_conn, ids["call_003"])["step"] == "crm_sync"


@pytest.mark.parametrize(
    ("tenant", "code"), [("ghost", "unknown_tenant"), ("ACME", "invalid_tenant")]
)
def test_rewind_library_rejects_bad_tenants(app_conn: Conn, tenant: str, code: str) -> None:
    with pytest.raises(JobsError) as excinfo:
        rewind(app_conn, tenant, ["call_001"], Step.MASK)

    assert excinfo.value.code == code
