"""Task 6.2 (builder's additions): `voxrelay.crm.sync` branches the acceptance tests leave open."""

import json
from collections.abc import Callable
from datetime import datetime
from typing import Any, Final

import httpx
import pytest

from tests.fakes.crm import BASE_URL, FakeCrm, NoopLimiter, no_sleep, zero_rand
from tests.fakes.crm_store import (
    CALL_ID,
    EXACT_0310_10,
    FakeStore,
    live_action,
    pending_complaint,
    pending_meeting,
    sync_input,
)
from tests.unit.test_crm_sync_unit import SLOT_0305_14, SLOT_0310_10, _env, _key, at
from voxrelay.crm.body import booking_body
from voxrelay.crm.client import CrmClient
from voxrelay.crm.store import MeetingState
from voxrelay.crm.sync import sync
from voxrelay.queue.errors import PermanentError

NOTE: Final = "n"
Handler = Callable[[httpx.Request], httpx.Response]


def _sync_with(handler: Handler, data: Any) -> FakeStore:
    store = FakeStore(data)
    client = CrmClient(
        BASE_URL,
        NoopLimiter(),
        transport=httpx.MockTransport(handler),
        sleep=no_sleep,
        rand=zero_rand,
    )
    try:
        sync(store, client, lambda: None)
    finally:
        client.close()
    return store


def _reply(routes: dict[tuple[str, str], tuple[int, Any]]) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        status, body = routes[(request.method, request.url.path)]
        return httpx.Response(status, content=json.dumps(body).encode())

    return handler


def test_a_complaint_flag_without_a_complaint_row_is_permanent() -> None:
    with _env(sync_input(has_complaint=True)) as (run, client, check_lease):
        with pytest.raises(PermanentError) as excinfo:
            sync(run.store, client, check_lease)

    assert excinfo.value.error.code == "complaint_missing"
    assert run.fake.requests == []


def test_a_pending_meeting_without_a_request_or_note_is_permanent() -> None:
    for meeting in (
        MeetingState("pending", None, NOTE, ()),
        MeetingState("pending", EXACT_0310_10, None, ()),
    ):
        with _env(sync_input(meeting=meeting)) as (run, client, check_lease):
            with pytest.raises(PermanentError) as excinfo:
                sync(run.store, client, check_lease)

        assert excinfo.value.error.code == "meeting_incomplete"
        assert run.fake.requests == []


def test_a_409_on_a_complaint_is_a_rejection_not_a_slot_conflict() -> None:
    handler = _reply(
        {
            ("GET", "/complaints"): (200, {"complaints": []}),
            ("POST", "/complaints"): (409, {"error": "x"}),
        }
    )

    with pytest.raises(PermanentError) as excinfo:
        _sync_with(handler, sync_input(complaint=pending_complaint()))

    assert excinfo.value.error.code == "http_409"


@pytest.mark.parametrize("slot", [None, 5, "garbage", "2027-03-10T10:00:00"])
def test_an_adopted_booking_with_an_unusable_slot_is_a_bad_response(slot: Any) -> None:
    record = {"id": "bk_1", "call_id": CALL_ID, "slot_start": slot}
    handler = _reply({("GET", "/bookings"): (200, {"bookings": [record]})})

    with pytest.raises(PermanentError) as excinfo:
        _sync_with(handler, sync_input(meeting=pending_meeting()))

    assert excinfo.value.error.code == "crm_bad_response"


@pytest.mark.parametrize("crm_id", [None, 5])
def test_an_adopted_record_without_a_string_id_is_a_bad_response(crm_id: Any) -> None:
    record = {"id": crm_id, "call_id": CALL_ID, "summary": "x"}
    handler = _reply({("GET", "/complaints"): (200, {"complaints": [record]})})

    with pytest.raises(PermanentError) as excinfo:
        _sync_with(handler, sync_input(complaint=pending_complaint()))

    assert excinfo.value.error.code == "crm_bad_response"


def test_a_live_booking_that_conflicts_fetches_the_slots_once_and_moves_on() -> None:
    fake = FakeCrm()
    fake.preoccupy(SLOT_0305_14)
    stored = booking_body(CALL_ID, at(SLOT_0305_14), None, NOTE)
    action = live_action(
        "booking", _key("booking", SLOT_0305_14), stored, at(SLOT_0305_14), "in_flight"
    )

    with _env(sync_input(meeting=pending_meeting(), actions=(action,)), fake) as (
        run,
        client,
        check_lease,
    ):
        sync(run.store, client, check_lease)

    assert run.fake.count("GET", "/slots") == 1
    assert [a.slot_start for (a,) in run.store.calls("record_conflict")] == [at(SLOT_0305_14)]
    assert [i[1] for i in run.store.calls("insert_action")] == [at(SLOT_0310_10)]
    assert datetime.fromisoformat(run.fake.bookings[-1]["slot_start"]) == at(SLOT_0310_10)
