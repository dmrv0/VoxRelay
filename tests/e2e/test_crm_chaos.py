"""Task 6.3: four workers against the real `crm-mock` with CHAOS=1 (opt-in: `-m e2e_chaos`).

21 synthetic recordings are seeded at `crm_sync` (the fake extractor never produces a meeting or
a complaint, so a fake-STT/LLM run would not reach the CRM). Four `run_worker` threads, each with
its own `CrmClient` and the shared Postgres limiter, drain the queue while the mock injects 429s,
500s, 8 s stalls and lost responses. Afterwards `GET /bookings` / `GET /complaints` and the
database must agree and hold no duplicate `call_id`. The mock's state and the database live for
the whole module: the second test rewinds the finished jobs and runs the workers again.
"""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

import psycopg
import pytest

from tests.integration.chaos_fixtures import crm_registry_builder, run_workers
from tests.integration.crm_mock_fixtures import RealCrm, reset_database, start_real_crm
from tests.integration.crm_seed_fixtures import PREBOOKED_STARTS, SeededCall, seed_at_crm_sync
from tests.integration.pg_activity import idle_in_transaction_count
from tests.integration.sqlutil import Conn
from voxrelay.config import Settings
from voxrelay.queue.model import Step

pytestmark = [pytest.mark.db, pytest.mark.e2e_chaos]

SEEDED: Final = 21
CONNECT_TIMEOUT_S: Final = 15
RETRYABLE: Final = frozenset({"transient", "ambiguous", "rate_limited"})
EXHAUSTED: Final = "attempts_exhausted"
# Exhaustion is allowed (terminal and visible) but with in-client retries it is rare: a run in
# which more jobs than this fail did not exercise the CRM path, it only ended.
MAX_FAILED: Final = 2
NO_SLOT: Final = frozenset({"no_slot_in_window", "no_slot_after_request"})
Record = dict[str, Any]

_JOBS: Final = (
    "SELECT r.external_id, j.state::text, j.step::text, j.last_error_class::text,"
    " j.last_error_code FROM jobs j JOIN recordings r ON r.id = j.recording_id"
    " ORDER BY r.external_id"
)
_MEETINGS: Final = (
    "SELECT r.external_id, j.state::text, m.status, m.crm_booking_id, m.booked_slot_start,"
    " m.follow_up_reason FROM meetings m JOIN recordings r ON r.id = m.recording_id"
    " JOIN jobs j ON j.recording_id = m.recording_id ORDER BY r.external_id"
)
_COMPLAINTS: Final = (
    "SELECT r.external_id, j.state::text, c.status, c.crm_complaint_id FROM complaints c"
    " JOIN recordings r ON r.id = c.recording_id JOIN jobs j ON j.recording_id = c.recording_id"
    " ORDER BY r.external_id"
)


@dataclass
class World:
    crm: RealCrm
    calls: list[SeededCall]
    settings: Settings
    database: str
    admin: Conn
    app: Conn
    drain_error: AssertionError | None
    after_first: tuple[list[Record], list[Record]]


def _connect(dsn: str) -> Conn:
    return psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S)


@pytest.fixture(scope="module")
def world(
    settings: Settings, test_database: str, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[World]:
    """Mock with chaos on, 21 jobs at `crm_sync`, four workers run until the queue is drained."""
    admin = _connect(settings.admin_dsn(test_database))
    app = _connect(settings.app_dsn(test_database))
    try:
        reset_database(admin)
        calls = seed_at_crm_sync(admin, "demo", SEEDED)
        with start_real_crm(tmp_path_factory.mktemp("crm"), chaos=True) as crm:
            drain_error: AssertionError | None = None
            try:
                run_workers(settings, test_database, admin, crm_registry_builder(crm.base_url))
            except AssertionError as failure:  # raised again by the tests, which own the verdict
                drain_error = failure
            yield World(crm, calls, settings, test_database, admin, app, drain_error, crm.records())
    finally:
        app.close()
        admin.close()


def _rows(admin: Conn, query: str) -> list[tuple[Any, ...]]:
    return admin.execute(query).fetchall()


def _states(admin: Conn) -> Counter[str]:
    return Counter(str(row[1]) for row in _rows(admin, _JOBS))


def _check_all_terminal(world: World) -> None:
    for external_id, state, step, error_class, code in _rows(world.admin, _JOBS):
        assert state in {"done", "failed"}, (external_id, state, step)
        if state == "failed":
            retryable = error_class in RETRYABLE
            assert retryable or code == EXHAUSTED, (external_id, step, error_class, code)


def _check_progress(world: World, bookings: list[Record], complaints: list[Record]) -> None:
    """The run did real work: nearly every job is done and the CRM holds what they created."""
    states = _states(world.admin)
    assert states["failed"] <= MAX_FAILED, dict(states)
    with_complaint = sum(1 for c in world.calls if c.complaint is not None)
    with_meeting = sum(1 for c in world.calls if c.meeting is not None)
    assert len(complaints) >= with_complaint - MAX_FAILED, len(complaints)
    assert len(bookings) >= with_meeting - 2 * MAX_FAILED - 1, len(bookings)  # a window may fill up


def _check_bookings(world: World, bookings: list[Record]) -> None:
    ends = {c.call_id: c.ended_at for c in world.calls}
    assert not [k for k, n in Counter(b["call_id"] for b in bookings).items() if n > 1]
    assert not [k for k, n in Counter(b["slot_start"] for b in bookings).items() if n > 1]
    for booking in bookings:
        assert booking["slot_start"] not in PREBOOKED_STARTS, booking["call_id"]
        start = datetime.fromisoformat(booking["slot_start"])
        assert start > ends[booking["call_id"]], booking["call_id"]


def _check_db_agrees(world: World, bookings: list[Record], complaints: list[Record]) -> None:
    done = {f"demo:{row[0]}" for row in _rows(world.admin, _JOBS) if row[1] == "done"}
    meetings = _rows(world.admin, _MEETINGS)
    db_booked = {(f"demo:{ext}", crm_id, slot) for ext, _, _, crm_id, slot, _ in meetings if crm_id}
    crm_booked = {
        (b["call_id"], b["id"], datetime.fromisoformat(b["slot_start"])) for b in bookings
    }
    assert {t for t in db_booked if t[0] in done} == {t for t in crm_booked if t[0] in done}
    assert db_booked <= crm_booked  # a failed job never claims a booking the CRM lacks
    for ext, state, status, _, _, reason in meetings:
        if state == "done":
            assert status in {"booked", "needs_follow_up"}, (ext, status)
            assert status == "booked" or reason in NO_SLOT, (ext, reason)
    db_made = {(f"demo:{ext}", cid) for ext, _, _, cid in _rows(world.admin, _COMPLAINTS) if cid}
    crm_made = {(c["call_id"], c["id"]) for c in complaints}
    assert {t for t in db_made if t[0] in done} == {t for t in crm_made if t[0] in done}
    assert db_made <= crm_made
    for ext, state, status, _ in _rows(world.admin, _COMPLAINTS):
        assert state != "done" or status == "created", (ext, status)


_ACTIONS: Final = "SELECT count(*), coalesce(sum(attempts), 0) FROM crm_actions"


def _check_chaos_happened(world: World) -> None:
    """The mock really injected faults: sends outnumber actions (the client retried in place).

    Every send bumps `crm_actions.attempts` (`mark_sent`), so more sends than actions means the
    client resent after a 429, 500, stall or lost response. Checked on `attempts`, not on
    `job_events`: the client's in-place retries absorb the faults, so no job attempt ends in a
    retry (measured: 0 `transient`/`rate_limited`/`ambiguous` events, 6-7 extra sends in ~36 over
    `CHAOS_SEED=6303`). Thread timing makes the exact count vary; the chance of no fault at all in
    ~35 sends at the mock's 25% fault rate is about 1 in 100,000.
    """
    actions, sends = _rows(world.admin, _ACTIONS)[0]
    assert actions > 0
    assert sends > actions, (actions, sends)
    assert world.crm.chaos is True


def _announce(capsys: pytest.CaptureFixture[str], label: str, world: World) -> None:
    states = _states(world.admin)
    bookings, complaints = world.crm.records()
    with capsys.disabled():
        print(  # noqa: T201 - the phase gate pastes this line
            f"{label}: done={states['done']} failed={states['failed']}"
            f" bookings={len(bookings)} complaints={len(complaints)}"
        )


def test_four_workers_chaos_no_duplicates(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    if world.drain_error is not None:
        raise world.drain_error
    bookings, complaints = world.crm.records()
    seeded = {c.call_id for c in world.calls}

    _announce(capsys, "chaos run", world)

    assert sum(_states(world.admin).values()) == SEEDED
    _check_chaos_happened(world)
    _check_all_terminal(world)  # 1
    _check_progress(world, bookings, complaints)
    assert {b["call_id"] for b in bookings} <= seeded
    _check_bookings(world, bookings)  # 2
    assert not [k for k, n in Counter(c["call_id"] for c in complaints).items() if n > 1]  # 3
    _check_db_agrees(world, bookings, complaints)  # 4
    assert idle_in_transaction_count(world.admin, world.database) == 0  # 5


def test_rerun_creates_no_new_records(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    if world.drain_error is not None:
        raise world.drain_error
    from voxrelay.queue.jobs import rewind_all  # noqa: PLC0415 - kept next to its only use

    before = world.crm.records()
    done_before = {row[0] for row in _rows(world.admin, _JOBS) if row[1] == "done"}
    failed_before = {f"demo:{row[0]}" for row in _rows(world.admin, _JOBS) if row[1] == "failed"}

    rewound = rewind_all(world.app, "demo", Step.CRM_SYNC)
    assert sorted(r.external_id for r in rewound) == [c.external_id for c in world.calls]
    run_workers(
        world.settings,
        world.database,
        world.admin,
        crm_registry_builder(world.crm.base_url),
    )
    _announce(capsys, "rerun", world)

    bookings, complaints = world.crm.records()
    _check_all_terminal(world)
    _check_progress(world, bookings, complaints)
    now_done = {row[0] for row in _rows(world.admin, _JOBS) if row[1] == "done"}
    assert done_before <= now_done  # a finished job stays finished
    _check_bookings(world, bookings)
    assert not [k for k, n in Counter(c["call_id"] for c in complaints).items() if n > 1]
    known = {r["id"] for r in [*before[0], *before[1]]}
    grown = {r["call_id"] for r in [*bookings, *complaints] if r["id"] not in known}
    assert grown <= failed_before  # only a job that had not finished may add a record
    if not failed_before:
        assert (bookings, complaints) == before
    _check_db_agrees(world, bookings, complaints)
