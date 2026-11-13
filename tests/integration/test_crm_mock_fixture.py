"""Task 6.3: self-checks of the harness (real mock subprocess, seed rows, four-thread runner).

These need none of Task 6.2's modules, so they pass before the CRM step exists: they pin that the
fixtures the reconciliation and chaos tests stand on do what those tests assume.
"""

import json
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import pytest

from tests.integration.chaos_fixtures import RegistryBuilder, run_workers
from tests.integration.crm_mock_fixtures import (
    RealCrm,
    crm_records,
    health_chaos,
    start_real_crm,
)
from tests.integration.crm_mock_fixtures import real_crm as real_crm  # noqa: PLC0414
from tests.integration.crm_seed_fixtures import (
    CALL_SECONDS,
    FIRST_CALL,
    PREBOOKED_STARTS,
    seed_at_crm_sync,
)
from tests.integration.pg_activity import idle_in_transaction_count
from tests.integration.sqlutil import Conn, column
from tests.support import REPO_ROOT
from voxrelay.config import Settings
from voxrelay.queue.model import Step
from voxrelay.steps.base import StepContext, StepResult

pytestmark = pytest.mark.db

SEEDED = 21
COMPLAINTS = 10
MEETINGS = 14
KIND_COUNTS = {"asap": 5, "exact": 5, "window": 4}
CREATED = 201
SLOT = "2027-03-10T10:00:00+03:00"
JOB_COUNT = 8
SLEEPY_STEP_S = 1.5


def _post(crm: RealCrm, path: str, key: str, body: dict[str, str]) -> httpx.Response:
    return httpx.post(
        crm.base_url + path, json=body, headers={"Idempotency-Key": key}, timeout=10.0
    )


def test_mock_runs_with_its_own_state_and_without_chaos(
    real_crm: Callable[[bool], RealCrm],
) -> None:
    crm = real_crm(False)

    health = httpx.get(f"{crm.base_url}/health", timeout=5.0).json()

    assert health == {"status": "ok", "chaos": False}
    assert crm_records(crm.base_url) == ([], [])
    assert crm.state_file.name == "state.json"
    assert crm.state_file.parent != REPO_ROOT / "crm-mock"


def test_chaos_flag_reaches_the_mock(real_crm: Callable[[bool], RealCrm]) -> None:
    assert httpx.get(f"{real_crm(True).base_url}/health", timeout=5.0).json()["chaos"] is True


def test_health_chaos_reports_what_the_mock_runs_with(
    real_crm: Callable[[bool], RealCrm],
) -> None:
    assert health_chaos(real_crm(True).base_url) is True
    assert health_chaos(real_crm(False).base_url) is False


def test_two_mocks_do_not_share_state(real_crm: Callable[[bool], RealCrm]) -> None:
    first, second = real_crm(False), real_crm(False)

    reply = _post(first, "/complaints", "k-1", {"call_id": "t:1", "summary": "s"})

    assert reply.status_code == CREATED
    assert len(first.records()[1]) == 1
    assert second.records() == ([], [])
    assert first.base_url != second.base_url
    assert json.loads(first.state_file.read_text())["complaints"][0]["call_id"] == "t:1"


def test_replay_is_visible_in_the_mock_answer(real_crm: Callable[[bool], RealCrm]) -> None:
    crm = real_crm(False)
    body = {"call_id": "t:1", "slot_start": SLOT}

    first = _post(crm, "/bookings", "k-1", body)
    again = _post(crm, "/bookings", "k-1", body)
    other = _post(crm, "/bookings", "k-1", {**body, "call_id": "t:2"})

    assert (first.status_code, again.status_code) == (CREATED, CREATED)
    assert "Idempotent-Replayed" not in first.headers
    assert again.headers["Idempotent-Replayed"] == "true"
    assert other.status_code == httpx.codes.UNPROCESSABLE_ENTITY
    assert len(crm.records()[0]) == 1


def test_mock_stops_after_the_block(tmp_path: Path) -> None:
    with start_real_crm(tmp_path, chaos=False) as crm:
        base_url, process = crm.base_url, crm.process

    assert process.poll() is not None
    with pytest.raises(httpx.TransportError):
        httpx.get(f"{base_url}/health", timeout=1.0)


def test_seed_at_crm_sync_shape(admin_conn: Conn) -> None:
    calls = seed_at_crm_sync(admin_conn, "demo", SEEDED)

    assert [c.external_id for c in calls][:2] == ["e2e_001", "e2e_002"]
    assert calls[-1].external_id == "e2e_021"
    assert calls[0].call_id == "demo:e2e_001"
    assert [c.recorded_at for c in calls][:2] == [FIRST_CALL, FIRST_CALL + timedelta(minutes=10)]
    assert all(c.recorded_at.utcoffset() == timedelta(hours=3) for c in calls)
    complaints = [c for c in calls if c.complaint is not None]
    assert len(complaints) == COMPLAINTS
    assert complaints[0].complaint == "Synthetic complaint 2"
    kinds = Counter(c.meeting[0] for c in calls if c.meeting is not None)
    assert kinds == KIND_COUNTS
    assert sum(kinds.values()) == MEETINGS
    states = admin_conn.execute("SELECT step::text, state::text, count(*) FROM jobs GROUP BY 1, 2")
    assert states.fetchall() == [("crm_sync", "queued", SEEDED)]
    assert column(admin_conn, "SELECT DISTINCT duration_s FROM transcripts") == [CALL_SECONDS]
    pending = column(admin_conn, "SELECT status FROM meetings UNION SELECT status FROM complaints")
    assert pending == ["pending"]
    ended = max(c.ended_at for c in calls)
    assert ended < datetime.fromisoformat("2027-03-05T13:00:00+03:00")


def test_prebooked_starts_match_the_mock_calendar() -> None:
    calendar = json.loads((REPO_ROOT / "crm-mock" / "calendar.json").read_text())
    prebooked = {slot["start"] for slot in calendar["slots"] if not slot["available"]}

    assert prebooked == PREBOOKED_STARTS


def _noop_builder(sleep_s: float = 0.0) -> RegistryBuilder:
    def handler(ctx: StepContext) -> StepResult:
        time.sleep(sleep_s)
        return StepResult()

    return lambda connect: ({Step.CRM_SYNC: handler}, lambda: None)


def test_run_workers_drains_the_queue(
    settings: Settings, test_database: str, admin_conn: Conn
) -> None:
    seed_at_crm_sync(admin_conn, "demo", JOB_COUNT)

    run_workers(settings, test_database, admin_conn, _noop_builder(), timeout_s=30.0)

    states = admin_conn.execute("SELECT step::text, state::text, count(*) FROM jobs GROUP BY 1, 2")
    assert states.fetchall() == [("done", "done", JOB_COUNT)]
    assert idle_in_transaction_count(admin_conn, test_database) == 0


def test_run_workers_reports_a_queue_that_does_not_drain(
    settings: Settings, test_database: str, admin_conn: Conn
) -> None:
    seed_at_crm_sync(admin_conn, "demo", 1)

    with pytest.raises(AssertionError, match="did not drain") as failure:
        run_workers(
            settings, test_database, admin_conn, _noop_builder(SLEEPY_STEP_S), timeout_s=0.5
        )

    assert "RECORDING" in str(failure.value)  # the render_status table is in the message
    assert "e2e_001" in str(failure.value)


def test_run_workers_reports_a_worker_that_cannot_start(
    settings: Settings, test_database: str, admin_conn: Conn
) -> None:
    seed_at_crm_sync(admin_conn, "demo", 1)

    def broken(connect: Callable[[], Conn]) -> tuple[dict[Step, object], Callable[[], None]]:
        raise ModuleNotFoundError("stand-in for a missing step module")

    with pytest.raises(AssertionError, match="workers crashed") as failure:
        run_workers(settings, test_database, admin_conn, broken, timeout_s=30.0)  # type: ignore[arg-type]

    assert "ModuleNotFoundError" in str(failure.value)
