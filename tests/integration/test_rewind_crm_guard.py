"""Task 6.2: a rewind that could change what the CRM already has is refused (`not_rewindable`).

"CRM-written" means any `crm_actions` row for the recording, a booked meeting or a created
complaint. A rewind to `crm_sync` stays allowed (it re-reads stored outcomes and sends nothing).
"""

from typing import Any

import pytest

from tests.cli_util import run_cli
from tests.integration.crm_fixtures import (
    ASAP,
    SLOT_0310_10,
    SUMMARY,
    insert_crm_action,
    seed_sync,
)
from tests.integration.queue_fixtures import count_events, job_row
from tests.integration.sqlutil import Conn
from voxrelay.queue.jobs import rewind, rewind_all
from voxrelay.queue.model import JobState, Step

pytestmark = pytest.mark.db

EXIT_OK = 0
EXIT_REJECTED = 2


def _done(admin: Conn, external_id: str = "call_001", tenant: str = "demo") -> Any:
    return seed_sync(
        admin,
        tenant=tenant,
        external_id=external_id,
        complaint=SUMMARY,
        meeting=ASAP,
        step="done",
        state="done",
    )


@pytest.mark.parametrize("target", ["extract", "mask"])
def test_rewind_extract_and_mask_refused_after_crm_action(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str], target: str
) -> None:
    seed = _done(admin_conn)
    insert_crm_action(admin_conn, "demo", seed.recording_id)
    before = job_row(admin_conn, seed.job_id)

    code = run_cli(["reprocess", "demo", "--from-step", target, "call_001"])

    assert code == EXIT_REJECTED
    assert capsys.readouterr().out.splitlines() == ["call_001 rejected not_rewindable state=done"]
    assert job_row(admin_conn, seed.job_id) == before
    assert count_events(admin_conn, seed.job_id, "reprocess") == 0


def test_rewind_to_crm_sync_is_still_accepted(
    admin_conn: Conn, cli_env: str, capsys: pytest.CaptureFixture[str]
) -> None:
    seed = _done(admin_conn)
    insert_crm_action(admin_conn, "demo", seed.recording_id)

    code = run_cli(["reprocess", "demo", "--from-step", "crm_sync", "call_001"])

    assert code == EXIT_OK
    assert capsys.readouterr().out.splitlines() == ["call_001 reprocessed step=crm_sync"]
    row = job_row(admin_conn, seed.job_id)
    assert (row["state"], row["step"]) == ("queued", "crm_sync")


def test_a_failed_job_with_a_crm_action_is_refused_too(admin_conn: Conn, app_conn: Conn) -> None:
    seed = seed_sync(admin_conn, complaint=SUMMARY, step="crm_sync", state="failed")
    insert_crm_action(admin_conn, "demo", seed.recording_id, status="failed_permanent")

    (result,) = rewind(app_conn, "demo", ["call_001"], Step.EXTRACT)

    assert (result.reprocessed, result.reason, result.state) == (
        False,
        "not_rewindable",
        JobState.FAILED,
    )


@pytest.mark.parametrize("written", ["booked", "created"])
def test_rewind_refused_when_booked_or_created_without_action(
    admin_conn: Conn, app_conn: Conn, written: str
) -> None:
    seed = _done(admin_conn)  # adopted records leave no crm_actions row
    if written == "booked":
        admin_conn.execute(
            "UPDATE meetings SET status = 'booked', booked_slot_start = %s,"
            " crm_booking_id = 'bk_adopted' WHERE recording_id = %s",
            (SLOT_0310_10, seed.recording_id),
        )
    else:
        admin_conn.execute(
            "UPDATE complaints SET status = 'created', crm_complaint_id = 'cp_adopted'"
            " WHERE recording_id = %s",
            (seed.recording_id,),
        )
    before = job_row(admin_conn, seed.job_id)

    results = [
        rewind(app_conn, "demo", ["call_001"], step)[0] for step in (Step.MASK, Step.EXTRACT)
    ]

    assert [(r.reprocessed, r.reason, r.state) for r in results] == [
        (False, "not_rewindable", JobState.DONE)
    ] * 2
    assert job_row(admin_conn, seed.job_id) == before
    assert rewind(app_conn, "demo", ["call_001"], Step.CRM_SYNC)[0].reprocessed


def test_any_action_row_blocks_only_its_own_recording(admin_conn: Conn, app_conn: Conn) -> None:
    seed = _done(admin_conn)  # pending rows only: nothing was written to the CRM
    insert_crm_action(admin_conn, "demo", seed.recording_id, status="failed_permanent")
    other = _done(admin_conn, "call_002")

    kept, moved = (
        rewind(app_conn, "demo", [rec], Step.EXTRACT)[0] for rec in ("call_001", "call_002")
    )

    assert (kept.reprocessed, moved.reprocessed) == (False, True)  # any action row blocks
    assert job_row(admin_conn, other.job_id)["step"] == "extract"


def test_rewind_all_skips_crm_written(admin_conn: Conn, app_conn: Conn) -> None:
    written = _done(admin_conn, "call_001")
    free = _done(admin_conn, "call_002")
    insert_crm_action(admin_conn, "demo", written.recording_id)
    before = job_row(admin_conn, written.job_id)

    results = rewind_all(app_conn, "demo", Step.EXTRACT)

    assert [r.external_id for r in results] == ["call_002"]
    assert job_row(admin_conn, written.job_id) == before
    assert job_row(admin_conn, free.job_id)["step"] == "extract"
    # call_002 now waits `queued` at `extract` (it has not reached crm_sync again), so only the
    # CRM-written recording is still eligible for a crm_sync rewind.
    assert [r.external_id for r in rewind_all(app_conn, "demo", Step.CRM_SYNC)] == ["call_001"]


def test_another_tenants_crm_action_does_not_block_this_one(
    admin_conn: Conn, app_conn: Conn
) -> None:
    mine = _done(admin_conn, "call_001", "demo")
    theirs = _done(admin_conn, "call_001", "acme")  # same external id, other tenant
    insert_crm_action(admin_conn, "acme", theirs.recording_id)

    (result,) = rewind(app_conn, "demo", ["call_001"], Step.EXTRACT)

    assert result.reprocessed
    assert job_row(admin_conn, mine.job_id)["step"] == "extract"
    assert job_row(admin_conn, theirs.job_id)["step"] == "done"
