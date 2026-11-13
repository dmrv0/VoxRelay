"""Task 6.2: the PLAN section 7 algorithm in `voxrelay.crm.sync`, over a fake store and `FakeCrm`.

`sync(store, crm, check_lease)` is driven with the in-memory `FakeStore` (its pinned interface is
documented in `tests/fakes/crm_store.py`) and a real `CrmClient` on `FakeCrm` (no waits). One
timeline records store calls and HTTP requests in order.
"""

import json
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

import pytest

import voxrelay.crm.sync as sync_module
from tests.fakes.crm import REUSED, FakeCrm, make_client
from tests.fakes.crm_store import (
    ASAP,
    CALL_ID,
    EXACT_0310_10,
    EXTERNAL_ID,
    NOTE,
    SUMMARY,
    TENANT,
    FakeStore,
    live_action,
    pending_complaint,
    pending_meeting,
    sync_input,
    window_of,
)
from voxrelay.crm.body import booking_body, call_id, complaint_body, idempotency_key
from voxrelay.crm.client import CrmClient
from voxrelay.crm.store import MeetingState, SyncInput
from voxrelay.crm.sync import sync
from voxrelay.logging import ALLOWED_KEYS
from voxrelay.queue.claim import LeaseLost
from voxrelay.queue.errors import AmbiguousError, PermanentError, RateLimitedError, TransientError
from voxrelay.scheduling.choose_slot import SlotChoice
from voxrelay.scheduling.model import RequestedWindow, RequestKind

SLOT_0310_10: Final = "2027-03-10T10:00:00+03:00"
SLOT_0305_12: Final = "2027-03-05T12:00:00+03:00"
SLOT_0305_14: Final = "2027-03-05T14:00:00+03:00"
SLOT_0305_15: Final = "2027-03-05T15:00:00+03:00"
MONDAY_SLOTS: Final = tuple(
    f"2027-03-08T{hour:02d}:00:00+03:00" for hour in (9, 10, 11, 14, 15, 16)
)  # 12:00 and 13:00 are prebooked
HOURS_3: Final = 3 * 3600.0
STATUS_UNPROCESSABLE: Final = 422
STATUS_CREATED: Final = 201
STALE_SLOT_COUNT: Final = 120
ACME_AND_OURS: Final = 2


def at(text: str) -> datetime:
    return datetime.fromisoformat(text)


@dataclass
class Run:
    store: FakeStore
    fake: FakeCrm
    timeline: list[str]
    lease_checks: int = 0


@contextmanager
def _env(
    data: SyncInput,
    fake: FakeCrm | None = None,
    check: Callable[[], None] | None = None,
    max_sends: int = 3,
) -> Iterator[tuple[Run, CrmClient, Callable[[], None]]]:
    crm_fake = fake or FakeCrm()
    timeline: list[str] = []
    crm_fake.on_request = lambda method, path, body: timeline.append(f"{method} {path}")
    store = FakeStore(data, timeline.append)
    run = Run(store, crm_fake, timeline)

    def check_lease() -> None:
        run.lease_checks += 1
        timeline.append("check_lease")
        if check is not None:
            check()

    client = make_client(crm_fake, max_sends=max_sends)
    try:
        yield run, client, check_lease
    finally:
        client.close()


def _run(data: SyncInput, fake: FakeCrm | None = None, **kwargs: Any) -> Run:
    with _env(data, fake, **kwargs) as (run, client, check_lease):
        sync(run.store, client, check_lease)
    return run


def _flow(run: Run) -> list[str]:
    """The timeline without lease checks (where they sit is the implementation's business)."""
    return [name for name in run.timeline if name != "check_lease"]


def _key(kind: str, slot: str | None = None) -> str:
    return idempotency_key(TENANT, EXTERNAL_ID, kind, slot)


def test_complaint_is_frozen_in_the_outbox_before_the_post() -> None:
    run = _run(sync_input(complaint=pending_complaint()))

    assert _flow(run) == [
        "load",
        "GET /complaints",
        "insert_action",
        "mark_sent",
        "POST /complaints",
        "record_success",
    ]
    (insert,) = run.store.calls("insert_action")
    assert insert == ("complaint", None, _key("complaint"), complaint_body(CALL_ID, SUMMARY))
    (post,) = run.fake.posts("/complaints")
    assert (post.key, post.body) == (_key("complaint"), complaint_body(CALL_ID, SUMMARY))
    ((_, status, record),) = [e[0:3] for e in run.store.calls("record_success")]
    assert status == STATUS_CREATED
    assert record["id"] == run.fake.complaints[0]["id"]


def test_booking_chooses_a_slot_freezes_the_body_and_posts_it() -> None:
    run = _run(sync_input(meeting=pending_meeting()))

    assert _flow(run) == [
        "load",
        "GET /bookings",
        "GET /slots",
        "insert_action",
        "mark_sent",
        "POST /bookings",
        "record_success",
    ]
    body = booking_body(CALL_ID, at(SLOT_0310_10), EXACT_0310_10.start, NOTE)
    assert run.store.calls("insert_action") == [
        ("booking", at(SLOT_0310_10), _key("booking", SLOT_0310_10), body)
    ]
    assert run.fake.posts("/bookings")[0].body == body
    assert run.fake.bookings[0]["slot_start"] == SLOT_0310_10


def test_asap_booking_sends_a_null_requested_start() -> None:
    run = _run(sync_input(meeting=pending_meeting(ASAP, "Requested as soon as possible")))

    (insert,) = run.store.calls("insert_action")
    assert insert[1] == at(SLOT_0305_12)
    assert json.loads(insert[3])["requested_start"] is None


def test_complaint_goes_first_then_the_booking() -> None:
    run = _run(sync_input(complaint=pending_complaint(), meeting=pending_meeting()))

    posts = [name for name in run.timeline if name.startswith("POST")]
    assert posts == ["POST /complaints", "POST /bookings"]
    assert run.timeline.index("POST /complaints") < run.timeline.index("GET /slots")
    assert len(run.fake.complaints) == len(run.fake.bookings) == 1


def test_never_books_before_the_call_ends() -> None:
    run = _run(sync_input(meeting=pending_meeting(ASAP, "n"), duration_s=HOURS_3))

    (insert,) = run.store.calls("insert_action")
    assert insert[1] == at(SLOT_0305_15)  # the call ends 14:10; 13:00 is prebooked


@pytest.mark.parametrize(
    "data",
    [
        sync_input(complaint=pending_complaint(), has_complaint=False),
        sync_input(has_complaint=False, has_meeting=True),  # the meeting row is missing
        sync_input(meeting=pending_meeting(), has_meeting=False),
        sync_input(meeting=MeetingState("booked", EXACT_0310_10, NOTE, ())),
        sync_input(meeting=MeetingState("needs_follow_up", EXACT_0310_10, NOTE, ())),
        sync_input(meeting=MeetingState("needs_follow_up", None, None, ()), has_meeting=True),
        sync_input(),
    ],
    ids=[
        "flag-off",
        "rows-missing",
        "meeting-flag-off",
        "booked",
        "follow-up",
        "no-window",
        "none",
    ],
)
def test_nothing_to_sync_makes_no_request(data: SyncInput) -> None:
    run = _run(data)

    assert run.fake.requests == []
    assert run.store.names() == ["load"]


def test_a_created_complaint_is_not_sent_again_but_the_booking_proceeds() -> None:
    from voxrelay.crm.store import ComplaintState  # noqa: PLC0415

    data = sync_input(
        complaint=ComplaintState("created", SUMMARY), meeting=pending_meeting(), has_complaint=True
    )

    run = _run(data)

    assert run.fake.complaints == []
    assert len(run.fake.bookings) == 1


@pytest.mark.parametrize("status", ["pending", "in_flight"])
def test_a_live_complaint_action_is_resent_unchanged(status: str) -> None:
    stored = b'{"call_id":"demo:call_001","summary":"an older frozen text"}'
    action = live_action("complaint", _key("complaint"), stored, status=status)

    run = _run(sync_input(complaint=pending_complaint("changed since"), actions=(action,)))

    assert run.store.calls("insert_action") == []
    assert run.fake.count("GET", "/complaints") == 0
    (post,) = run.fake.posts()
    assert (post.key, post.body) == (_key("complaint"), stored)
    assert run.store.calls("record_success")[0][0] == action


def test_a_live_booking_action_is_resent_without_choosing_a_slot() -> None:
    stored = booking_body(CALL_ID, at(SLOT_0305_14), None, "older frozen note")
    action = live_action(
        "booking", _key("booking", SLOT_0305_14), stored, at(SLOT_0305_14), "pending"
    )

    run = _run(sync_input(meeting=pending_meeting(), actions=(action,)))

    assert run.store.calls("insert_action") == []
    assert (run.fake.count("GET", "/slots"), run.fake.count("GET", "/bookings")) == (0, 0)
    (post,) = run.fake.posts()
    assert (post.key, post.body) == (_key("booking", SLOT_0305_14), stored)
    assert run.fake.bookings[0]["slot_start"] == SLOT_0305_14


def test_an_existing_complaint_is_adopted_without_a_post() -> None:
    fake = FakeCrm()
    record = fake.preload("/complaints", "vxr-" + "1" * 32, {"call_id": CALL_ID, "summary": "x"})

    run = _run(sync_input(complaint=pending_complaint()), fake)

    assert run.store.calls("adopt_complaint") == [(record["id"],)]
    assert (run.store.calls("insert_action"), run.fake.posts()) == ([], [])


def test_an_existing_booking_is_adopted_with_its_slot_and_no_slot_fetch() -> None:
    fake = FakeCrm()
    record = fake.preload(
        "/bookings", "vxr-" + "2" * 32, {"call_id": CALL_ID, "slot_start": SLOT_0310_10}
    )

    run = _run(sync_input(meeting=pending_meeting()), fake)

    assert run.store.calls("adopt_booking") == [(at(SLOT_0310_10), record["id"])]
    assert (run.store.calls("insert_action"), run.fake.posts()) == ([], [])
    assert run.fake.count("GET", "/slots") == 0


def test_another_tenants_record_is_not_adopted() -> None:
    fake = FakeCrm()
    fake.preload(
        "/complaints", "vxr-" + "3" * 32, {"call_id": f"acme:{EXTERNAL_ID}", "summary": "x"}
    )

    run = _run(sync_input(complaint=pending_complaint()), fake)

    assert run.store.calls("adopt_complaint") == []
    assert len(run.fake.complaints) == ACME_AND_OURS


def _mismatch_setup(kind: str, found: bool) -> tuple[FakeCrm, SyncInput, str]:
    """A live action whose key the CRM already holds for a different body."""
    fake = FakeCrm()
    owner = CALL_ID if found else "someone:else"
    if kind == "complaint":
        key = _key("complaint")
        stored = complaint_body(CALL_ID, SUMMARY)
        record = fake.preload("/complaints", key, {"call_id": owner, "summary": "other text"})
        action = live_action("complaint", key, stored)
        return fake, sync_input(complaint=pending_complaint(), actions=(action,)), record["id"]
    key = _key("booking", SLOT_0310_10)
    stored = booking_body(CALL_ID, at(SLOT_0310_10), EXACT_0310_10.start, NOTE)
    record = fake.preload(
        "/bookings", key, {"call_id": owner, "slot_start": SLOT_0310_10, "note": "other"}
    )
    action = live_action("booking", key, stored, at(SLOT_0310_10))
    return fake, sync_input(meeting=pending_meeting(), actions=(action,)), record["id"]


@pytest.mark.parametrize("kind", ["complaint", "booking"])
def test_key_mismatch_with_the_record_found_is_rejected_then_adopted(kind: str) -> None:
    fake, data, crm_id = _mismatch_setup(kind, found=True)

    run = _run(data, fake)

    ((action, status),) = run.store.calls("record_rejected")
    assert (action.kind, status) == (kind, STATUS_UNPROCESSABLE)
    if kind == "complaint":
        assert run.store.calls("adopt_complaint") == [(crm_id,)]
    else:
        assert run.store.calls("adopt_booking") == [(at(SLOT_0310_10), crm_id)]
    assert run.store.calls("record_success") == []


def test_complaint_key_mismatch_without_a_record_is_permanent() -> None:
    fake, data, _ = _mismatch_setup("complaint", found=False)

    with pytest.raises(PermanentError) as excinfo:
        _run(data, fake)

    assert excinfo.value.error.code == "crm_key_mismatch"
    assert REUSED not in str(excinfo.value)


def test_booking_key_mismatch_without_a_record_is_a_conflict_and_the_next_slot_is_tried() -> None:
    fake, data, _ = _mismatch_setup("booking", found=False)

    run = _run(data, fake)

    ((conflicted,),) = run.store.calls("record_conflict")
    assert (conflicted.kind, conflicted.slot_start) == ("booking", at(SLOT_0310_10))
    assert run.store.calls("adopt_booking") == []
    ours = [b for b in run.fake.bookings if b["call_id"] == CALL_ID]
    assert [b["slot_start"] for b in ours] == ["2027-03-10T11:00:00+03:00"]


def test_a_rejected_booking_is_failed_permanent_with_the_http_code() -> None:
    fake = FakeCrm()
    fake.advertise("2027-03-05T11:30:00+03:00", "2027-03-05T12:30:00+03:00")  # unknown to the CRM
    store_data = sync_input(meeting=pending_meeting(ASAP, "n"))

    with _env(store_data, fake) as (run, client, check_lease):
        with pytest.raises(PermanentError) as excinfo:
            sync(run.store, client, check_lease)

    assert excinfo.value.error.code == "http_422"
    ((action, status),) = run.store.calls("record_rejected")
    assert (action.kind, action.slot_start, status) == (
        "booking",
        at("2027-03-05T11:30:00+03:00"),
        STATUS_UNPROCESSABLE,
    )


def test_a_rejected_complaint_is_failed_permanent() -> None:
    with _env(sync_input(complaint=pending_complaint(summary=""))) as (run, client, check_lease):
        with pytest.raises(PermanentError) as excinfo:
            sync(run.store, client, check_lease)

    assert excinfo.value.error.code == "http_422"
    assert len(run.store.calls("record_rejected")) == 1


def test_409_moves_to_the_next_slot_with_the_slots_already_fetched() -> None:
    fake = FakeCrm()
    fake.preoccupy(SLOT_0305_12)
    fake.stale(SLOT_0305_12)

    run = _run(sync_input(meeting=pending_meeting(ASAP, "n")), fake)

    inserts = run.store.calls("insert_action")
    assert [i[1] for i in inserts] == [at(SLOT_0305_12), at(SLOT_0305_14)]
    assert inserts[0][2] != inserts[1][2]  # a new slot is a new key
    ((conflicted,),) = run.store.calls("record_conflict")
    assert conflicted.slot_start == at(SLOT_0305_12)
    assert run.fake.count("GET", "/slots") == 1  # DECISION 62-4: no re-fetch after a 409
    assert [b["slot_start"] for b in run.fake.bookings][-1] == SLOT_0305_14


def test_tried_slots_are_excluded_from_the_start() -> None:
    meeting = pending_meeting(ASAP, "n", tried=(at(SLOT_0305_12),))

    run = _run(sync_input(meeting=meeting))

    assert [i[1] for i in run.store.calls("insert_action")] == [at(SLOT_0305_14)]
    assert run.store.calls("record_conflict") == []


def test_every_slot_of_the_window_taken_ends_in_a_follow_up() -> None:
    fake = FakeCrm()
    for start in MONDAY_SLOTS:
        fake.preoccupy(start)
    fake.stale(*MONDAY_SLOTS)
    window = window_of("2027-03-08T00:00:00+03:00", "2027-03-09T00:00:00+03:00")

    run = _run(sync_input(meeting=pending_meeting(window, "n")), fake)

    assert len(run.store.calls("record_conflict")) == len(MONDAY_SLOTS)
    assert len(run.fake.posts("/bookings")) == len(MONDAY_SLOTS)
    assert run.store.calls("follow_up") == [("no_slot_in_window",)]
    assert run.fake.count("GET", "/slots") == 1


def test_the_conflict_loop_is_bounded_by_the_slot_count(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCrm()
    fake.preoccupy(SLOT_0305_12)
    fake.stale(SLOT_0305_12)
    monkeypatch.setattr(
        sync_module, "choose_slot", lambda *a, **k: SlotChoice(at(SLOT_0305_12), None)
    )

    with _env(sync_input(meeting=pending_meeting(ASAP, "n")), fake) as (run, client, check_lease):
        with pytest.raises(PermanentError) as excinfo:
            sync(run.store, client, check_lease)

    assert excinfo.value.error.code == "slot_loop_exhausted"
    assert len(fake.posts("/bookings")) <= STALE_SLOT_COUNT


def test_no_slot_in_a_window_is_a_follow_up_and_zero_posts() -> None:
    saturday = window_of("2027-03-06T00:00:00+03:00", "2027-03-07T00:00:00+03:00")

    run = _run(sync_input(meeting=pending_meeting(saturday, "n")))

    assert run.store.calls("follow_up") == [("no_slot_in_window",)]
    assert run.fake.posts() == []
    assert run.store.calls("insert_action") == []


def test_no_slot_after_an_exact_request_is_a_follow_up_and_zero_posts() -> None:
    after_the_calendar = RequestedWindow(RequestKind.EXACT, at("2027-03-19T18:00:00+03:00"), None)

    run = _run(sync_input(meeting=pending_meeting(after_the_calendar, "n")))

    assert run.store.calls("follow_up") == [("no_slot_after_request",)]
    assert run.fake.posts() == []
    assert run.store.calls("insert_action") == []


def test_the_lease_is_checked_before_the_post_and_a_loss_sends_nothing() -> None:
    def lose() -> None:
        raise LeaseLost(uuid.uuid4())

    with _env(sync_input(complaint=pending_complaint()), check=lose) as (run, client, check_lease):
        with pytest.raises(LeaseLost):
            sync(run.store, client, check_lease)

    assert run.fake.posts() == []
    assert run.lease_checks >= 1


def test_the_lease_check_comes_before_every_post() -> None:
    run = _run(sync_input(complaint=pending_complaint(), meeting=pending_meeting()))

    for index, name in enumerate(run.timeline):
        if name.startswith("POST"):
            assert "check_lease" in run.timeline[:index]
    assert run.timeline[run.timeline.index("POST /bookings") - 1] in {"mark_sent", "check_lease"}


@pytest.mark.parametrize(
    ("fault", "error_type"),
    [("500", TransientError), ("timeout", AmbiguousError), ("429", RateLimitedError)],
)
def test_retryable_failures_propagate_and_record_no_outcome(
    fault: str, error_type: type[Exception]
) -> None:
    fake = FakeCrm()
    fake.script("POST /complaints", fault, fault, fault)

    with _env(sync_input(complaint=pending_complaint()), fake) as (run, client, check_lease):
        with pytest.raises(error_type):
            sync(run.store, client, check_lease)

    assert len(run.store.calls("insert_action")) == 1
    for name in ("record_success", "record_conflict", "record_rejected", "adopt_complaint"):
        assert run.store.calls(name) == []
    assert run.store.calls("mark_sent") != []


def test_a_read_failure_before_the_outbox_row_leaves_no_row() -> None:
    fake = FakeCrm()
    fake.script("GET /slots", "500", "500", "500")

    with _env(sync_input(meeting=pending_meeting()), fake) as (run, client, check_lease):
        with pytest.raises(TransientError):
            sync(run.store, client, check_lease)

    assert run.store.calls("insert_action") == []
    assert run.fake.posts() == []


def test_call_id_uses_the_tenant_prefix() -> None:
    run = _run(sync_input(complaint=pending_complaint()))

    assert json.loads(run.fake.posts()[0].body)["call_id"] == call_id(TENANT, EXTERNAL_ID)
    assert call_id(TENANT, EXTERNAL_ID) == CALL_ID


def test_crm_log_lines_carry_the_job_context_and_only_allow_listed_keys(
    caplog: pytest.LogCaptureFixture,
) -> None:
    context: dict[str, str | int] = {"recording_id": str(uuid.uuid4()), "attempt": 2}
    caplog.set_level("INFO", logger="voxrelay.crm.sync")

    with _env(sync_input(complaint=pending_complaint())) as (run, client, check_lease):
        sync(run.store, client, check_lease, context=context)

    records = [r for r in caplog.records if str(r.msg).startswith("crm.")]
    assert [str(r.msg) for r in records] == ["crm.complaint_created"]
    for record in records:
        assert getattr(record, "recording_id") == context["recording_id"]  # noqa: B009
        assert getattr(record, "attempt") == context["attempt"]  # noqa: B009
        assert {"tenant_id", "step", "recording_id", "attempt"} <= ALLOWED_KEYS
