"""Task 6.2: the real `crm_sync` step on real Postgres and `FakeCrm` (exactly-once under chaos).

Run through `run_once`, so the claim, the lease, the heartbeat, the fenced advance and the retry
bookkeeping are the production ones. Times are Europe/Istanbul; everything is fictional.
"""

import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Final

import pytest

from tests.cli_util import run_cli
from tests.fakes.crm import FakeCrm, NoopLimiter, make_client
from tests.integration.crm_fixtures import (
    ASAP,
    EXACT_0309_16,
    EXACT_0310_10,
    SLOT_0305_14,
    SLOT_0310_09,
    SLOT_0310_10,
    SLOT_0310_11,
    SUMMARY,
    action_rows,
    complaint_of,
    insert_crm_action,
    make_due,
    meeting_of,
    run_sync,
    seed_sync,
)
from tests.integration.meetings_fixtures import meeting, reply
from tests.integration.pg_activity import idle_in_transaction_count
from tests.integration.probes import LogProbe, leaked
from tests.integration.queue_fixtures import (
    count_events,
    force_expire,
    insert_job,
    job_json,
    job_row,
    take_over,
)
from tests.integration.sqlutil import Conn, insert_recording
from tests.integration.transcribe_fixtures import (
    default_wav,
    fixed_cipher,
    run_registry,
    transcribe_step,
)
from voxrelay.crm.body import booking_body, complaint_body, idempotency_key
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.llm.fake_extract import FakeIntentExtractor
from voxrelay.queue.jobs import rewind
from voxrelay.queue.model import Outcome, Step
from voxrelay.steps.base import StepHandler
from voxrelay.steps.crm_sync import CrmSyncStep
from voxrelay.steps.extract import ExtractStep
from voxrelay.steps.mask import MaskStep

pytestmark = pytest.mark.db

CALL_ID: Final = "demo:call_001"
SLOT_COUNT_PREBOOKED: Final = 6
CREATED: Final = 201
UNPROCESSABLE: Final = 422
RETRY_AFTER_S: Final = 1.0
SENDS: Final = 3
LOST_AND_RESEND: Final = 2
TWO_TENANTS: Final = 2
EXPECTED_NEEDLES: Final = 7  # summary, note, two keys, two ids, a word
EXIT_OK: Final = 0
LEASE_LOST_EVENTS: Final = 2
NOTE_0310_10: Final = "Requested 2027-03-10 10:00 (Europe/Istanbul)"
NOTE_0309_16: Final = "Requested 2027-03-09 16:00 (Europe/Istanbul)"


def at(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _key(kind: str, slot: str | None = None, tenant: str = "demo") -> str:
    return idempotency_key(tenant, "call_001", kind, slot)


def test_complaint_and_booking_are_created_once(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, complaint=SUMMARY, meeting=EXACT_0310_10)
    fake = FakeCrm()

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.OK
    job = job_row(admin_conn, seed.job_id)
    assert (job["step"], job["state"]) == ("done", "done")
    (complaint,) = fake.complaints
    (booking,) = fake.bookings
    assert (complaint["call_id"], booking["call_id"]) == (CALL_ID, CALL_ID)
    assert complaint["summary"] == SUMMARY
    assert (booking["slot_start"], booking["note"]) == (SLOT_0310_10, NOTE_0310_10)
    assert booking["requested_start"] == SLOT_0310_10
    stored_complaint = complaint_of(admin_conn, seed.recording_id)
    assert (stored_complaint["status"], stored_complaint["crm_complaint_id"]) == (
        "created",
        complaint["id"],
    )
    stored_meeting = meeting_of(admin_conn, seed.recording_id)
    assert (stored_meeting["status"], stored_meeting["crm_booking_id"]) == ("booked", booking["id"])
    assert stored_meeting["booked_slot_start"] == at(SLOT_0310_10)
    rows = {row["kind"]: row for row in action_rows(admin_conn)}
    assert {k: (r["status"], r["http_status"], r["attempts"]) for k, r in rows.items()} == {
        "complaint": ("succeeded", CREATED, 1),
        "booking": ("succeeded", CREATED, 1),
    }
    assert rows["complaint"]["request_json"].encode() == complaint_body(CALL_ID, SUMMARY)
    assert rows["booking"]["request_json"].encode() == booking_body(
        CALL_ID, at(SLOT_0310_10), at(SLOT_0310_10), NOTE_0310_10
    )
    assert (rows["complaint"]["idempotency_key"], rows["booking"]["idempotency_key"]) == (
        _key("complaint"),
        _key("booking", SLOT_0310_10),
    )
    assert rows["booking"]["slot_start"] == at(SLOT_0310_10)
    assert rows["complaint"]["slot_start"] is None


def test_summary_persisted_before_post(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed_sync(admin_conn, complaint=SUMMARY)
    fake = FakeCrm()
    seen: list[tuple[bytes, str]] = []

    def look(method: str, path: str, body: bytes) -> None:
        if method == "POST":
            rows = admin_conn.execute("SELECT request_json, status FROM crm_actions").fetchall()
            seen.extend((row[0].encode(), row[1]) for row in rows)
            assert rows, "the outbox row must be committed before the first POST"
            assert rows[0][0].encode() == body

    fake.on_request = look

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.OK
    assert seen
    assert {body for body, _ in seen} == {complaint_body(CALL_ID, SUMMARY)}
    assert {status for _, status in seen} <= {"pending", "in_flight"}


@pytest.mark.parametrize("max_sends", [1, 3])
@pytest.mark.parametrize("kind", ["complaint", "booking"])
def test_commit_then_drop_exactly_one(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], kind: str, max_sends: int
) -> None:
    seed = seed_sync(
        admin_conn,
        complaint=SUMMARY if kind == "complaint" else None,
        meeting=EXACT_0310_10 if kind == "booking" else None,
    )
    fake = FakeCrm()
    fake.script(f"POST /{kind}s", "lost")

    first = run_sync(app_conn, connect_app, fake, max_sends=max_sends)
    if max_sends == 1:
        assert first.outcome is Outcome.AMBIGUOUS  # the answer was lost: a retry, not a failure
        job = job_row(admin_conn, seed.job_id)
        assert (job["state"], job["step"], job["last_error_code"]) == (
            "retry_wait",
            "crm_sync",
            "connection_lost",
        )
        make_due(admin_conn, seed.job_id)
        assert run_sync(app_conn, connect_app, fake, max_sends=max_sends).outcome is Outcome.OK
    else:
        assert first.outcome is Outcome.OK

    records = fake.bookings if kind == "booking" else fake.complaints
    assert [r["call_id"] for r in records] == [CALL_ID]  # exactly one record for the call
    posts = fake.posts()
    assert len(posts) == LOST_AND_RESEND
    assert len({p.key for p in posts}) == 1
    assert len({p.body for p in posts}) == 1
    assert posts[1].replayed
    (row,) = action_rows(admin_conn)
    assert (row["status"], row["http_status"]) == ("succeeded", CREATED)
    if kind == "booking":
        stored = meeting_of(admin_conn, seed.recording_id)
        assert (stored["status"], stored["crm_booking_id"]) == ("booked", records[0]["id"])
    else:
        stored = complaint_of(admin_conn, seed.recording_id)
        assert (stored["status"], stored["crm_complaint_id"]) == ("created", records[0]["id"])
    assert job_row(admin_conn, seed.job_id)["state"] == "done"


def test_booking_body_bytes_identical_across_retries(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, meeting=EXACT_0310_10)
    fake = FakeCrm()
    fake.script("POST /bookings", "500", "timeout", "lost")

    first = run_sync(app_conn, connect_app, fake)

    assert first.outcome is Outcome.AMBIGUOUS
    admin_conn.execute(
        "UPDATE meetings SET note = 'edited after the outbox row was written'"
        " WHERE recording_id = %s",
        (seed.recording_id,),
    )
    make_due(admin_conn, seed.job_id)
    second = run_sync(app_conn, connect_app, fake)

    assert second.outcome is Outcome.OK
    posts = fake.posts("/bookings")
    assert len(posts) == SENDS + 1
    assert len({p.body for p in posts}) == 1  # byte-equal across every send and both attempts
    assert len({p.key for p in posts}) == 1
    assert fake.count("GET", "/slots") == 1  # the second attempt did not choose a slot again
    (booking,) = fake.bookings
    assert booking["note"] == NOTE_0310_10
    (row,) = action_rows(admin_conn)
    assert row["request_json"].encode() == posts[0].body
    assert meeting_of(admin_conn, seed.recording_id)["status"] == "booked"


def test_409_moves_to_next_slot(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, meeting=EXACT_0309_16)  # 03-09 15:00 and 16:00 are prebooked
    fake = FakeCrm()
    fake.preoccupy(SLOT_0310_09)
    fake.stale(SLOT_0310_09)  # /slots still offers the slot that POST will refuse

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.OK
    first, second = fake.posts("/bookings")
    assert (first.status, second.status) == (409, CREATED)
    assert first.key != second.key
    assert (first.key, second.key) == (_key("booking", SLOT_0310_09), _key("booking", SLOT_0310_10))
    assert fake.count("GET", "/slots") == 1
    stored = meeting_of(admin_conn, seed.recording_id)
    assert stored["tried_slots"] == [at(SLOT_0310_09)]
    assert (stored["status"], stored["booked_slot_start"]) == ("booked", at(SLOT_0310_10))
    statuses = sorted((r["status"], r["slot_start"]) for r in action_rows(admin_conn))
    assert statuses == [("conflict", at(SLOT_0310_09)), ("succeeded", at(SLOT_0310_10))]
    assert job_row(admin_conn, seed.job_id)["state"] == "done"


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        (("exact", "2027-03-19T18:00:00+03:00", None), "no_slot_after_request"),
        (("window", "2027-03-06T00:00:00+03:00", "2027-03-07T00:00:00+03:00"), "no_slot_in_window"),
    ],
)
def test_no_slot_follow_up(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    spec: tuple[str, str, str | None],
    reason: str,
) -> None:
    seed = seed_sync(admin_conn, meeting=spec)
    fake = FakeCrm()

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.OK
    stored = meeting_of(admin_conn, seed.recording_id)
    assert (stored["status"], stored["follow_up_reason"]) == ("needs_follow_up", reason)
    assert fake.posts() == []
    assert action_rows(admin_conn) == []
    job = job_row(admin_conn, seed.job_id)
    assert (job["step"], job["state"]) == ("done", "done")


def test_never_books_before_call_end(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(
        admin_conn,
        recorded_at=at("2027-03-05T12:40:00+03:00"),
        duration_s=300.0,
        meeting=ASAP,
    )
    fake = FakeCrm()

    run_sync(app_conn, connect_app, fake)

    (booking,) = fake.bookings
    assert booking["slot_start"] == SLOT_0305_14  # 13:00 is prebooked; the call ends 12:51
    assert meeting_of(admin_conn, seed.recording_id)["booked_slot_start"] == at(SLOT_0305_14)
    assert booking["requested_start"] is None


def test_unknown_slot_is_permanent(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, meeting=ASAP)
    fake = FakeCrm()
    fake.advertise("2027-03-05T11:30:00+03:00", "2027-03-05T12:30:00+03:00")

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, seed.job_id)
    assert (job["state"], job["step"]) == ("failed", "crm_sync")
    assert (job["last_error_class"], job["last_error_code"]) == ("permanent", "http_422")
    assert "unknown_slot" not in job_json(admin_conn, seed.job_id)  # provider text is never kept
    (row,) = action_rows(admin_conn)
    assert (row["status"], row["http_status"]) == ("failed_permanent", UNPROCESSABLE)
    assert meeting_of(admin_conn, seed.recording_id)["status"] == "pending"
    assert fake.bookings == []


def test_rate_limited_refunds_attempt(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, complaint=SUMMARY)
    fake = FakeCrm()
    fake.script("POST /complaints", "429", "429", "429")
    limiter = NoopLimiter()

    outcome = run_sync(app_conn, connect_app, fake, limiter=limiter)

    assert outcome.outcome is Outcome.RATE_LIMITED
    job = job_row(admin_conn, seed.job_id)
    assert (job["state"], job["step"], job["attempts"]) == ("retry_wait", "crm_sync", 0)
    assert (job["rate_limited_waits"], job["last_error_code"]) == (1, "http_429")
    assert limiter.penalties == [RETRY_AFTER_S] * SENDS
    make_due(admin_conn, seed.job_id)
    assert run_sync(app_conn, connect_app, fake, limiter=limiter).outcome is Outcome.OK
    assert len(fake.complaints) == 1


def test_server_errors_consume_an_attempt_and_the_retry_resends_the_same_row(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, complaint=SUMMARY)
    fake = FakeCrm()
    fake.script("POST /complaints", "500", "500", "500")

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.TRANSIENT
    job = job_row(admin_conn, seed.job_id)
    assert (job["state"], job["attempts"], job["last_error_code"]) == ("retry_wait", 1, "http_500")
    (row,) = action_rows(admin_conn)
    assert row["status"] in {"pending", "in_flight"}
    make_due(admin_conn, seed.job_id)
    assert run_sync(app_conn, connect_app, fake).outcome is Outcome.OK
    assert len(action_rows(admin_conn)) == 1
    assert len({p.key for p in fake.posts()}) == 1


def test_stale_worker_fenced(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, meeting=EXACT_0310_10)
    fake = FakeCrm()
    thief = connect_app()
    stolen: list[bool] = []

    def steal(method: str, path: str, body: bytes) -> None:
        if method == "POST" and not stolen:
            stolen.append(True)
            take_over(admin_conn, thief, seed.job_id, "w-thief")

    fake.on_request = steal

    stale = run_sync(app_conn, connect_app, fake)

    assert stale.outcome is Outcome.LEASE_LOST
    # the takeover's claim wrote `lease_expired`, the stale worker wrote one `lease_lost` event
    assert count_events(admin_conn, seed.job_id, "lease_lost") == LEASE_LOST_EVENTS
    own = admin_conn.execute(
        "SELECT count(*) FROM job_events WHERE job_id = %s AND error_code = 'lease_lost'",
        (seed.job_id,),
    ).fetchone()
    assert own == (1,)
    assert len(fake.bookings) == 1  # the CRM committed it; the stale worker could not record it
    stored = meeting_of(admin_conn, seed.recording_id)
    assert (stored["status"], stored["crm_booking_id"]) == ("pending", None)
    (row,) = action_rows(admin_conn)
    assert (row["status"], row["http_status"]) != ("succeeded", CREATED)

    force_expire(admin_conn, seed.job_id)
    fake.on_request = None
    owner = run_sync(app_conn, connect_app, fake)

    assert owner.outcome is Outcome.OK
    assert len(fake.bookings) == 1
    assert fake.posts()[-1].replayed
    (done,) = action_rows(admin_conn)
    assert done["status"] == "succeeded"
    assert meeting_of(admin_conn, seed.recording_id)["crm_booking_id"] == fake.bookings[0]["id"]


def test_no_transaction_open_during_http(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], test_database: str
) -> None:
    seed_sync(admin_conn, complaint=SUMMARY, meeting=EXACT_0310_10)
    fake = FakeCrm()
    fake.script("POST /complaints", "500", None)
    open_sessions: list[int] = []
    fake.on_request = lambda m, p, b: open_sessions.append(
        idle_in_transaction_count(admin_conn, test_database)
    )

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.OK
    assert len(open_sessions) >= SENDS + 1  # GETs and POSTs were all observed
    assert open_sessions == [0] * len(open_sessions)


def test_nothing_to_sync_goes_done(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn)
    fake = FakeCrm()

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.OK
    assert fake.requests == []
    assert job_row(admin_conn, seed.job_id)["state"] == "done"


def test_rerun_done_job_makes_no_requests(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, complaint=SUMMARY, meeting=EXACT_0310_10)
    fake = FakeCrm()
    assert run_sync(app_conn, connect_app, fake).outcome is Outcome.OK
    before = len(fake.requests)

    (result,) = rewind(app_conn, "demo", ["call_001"], Step.CRM_SYNC)
    assert result.reprocessed
    assert run_sync(app_conn, connect_app, fake).outcome is Outcome.OK

    assert len(fake.requests) == before  # no POST, no GET /slots, no reconciliation read
    assert (len(fake.complaints), len(fake.bookings)) == (1, 1)
    assert job_row(admin_conn, seed.job_id)["state"] == "done"


def test_an_existing_record_is_adopted_after_state_loss(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    seed = seed_sync(admin_conn, complaint=SUMMARY, meeting=EXACT_0310_10)
    fake = FakeCrm()
    complaint = fake.preload("/complaints", "vxr-" + "1" * 32, {"call_id": CALL_ID, "summary": "x"})
    booking = fake.preload(
        "/bookings", "vxr-" + "2" * 32, {"call_id": CALL_ID, "slot_start": SLOT_0310_11}
    )

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.OK
    assert fake.posts() == []
    assert complaint_of(admin_conn, seed.recording_id)["crm_complaint_id"] == complaint["id"]
    stored = meeting_of(admin_conn, seed.recording_id)
    assert (stored["status"], stored["crm_booking_id"]) == ("booked", booking["id"])
    assert stored["booked_slot_start"] == at(SLOT_0310_11)
    assert action_rows(admin_conn) == []
    assert job_row(admin_conn, seed.job_id)["state"] == "done"


def _outbox_with_foreign_key_owner(admin: Conn, fake: FakeCrm, owner: str) -> Any:
    seed = seed_sync(admin, complaint=SUMMARY)
    key = _key("complaint")
    fake.preload("/complaints", key, {"call_id": owner, "summary": "someone else's text"})
    insert_crm_action(
        admin,
        "demo",
        seed.recording_id,
        idempotency_key=key,
        status="in_flight",
        request_json=complaint_body(CALL_ID, SUMMARY).decode(),
    )
    return seed


def test_key_mismatch_adopts_the_record_by_call_id(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    fake = FakeCrm()
    seed = _outbox_with_foreign_key_owner(admin_conn, fake, CALL_ID)

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.OK
    (row,) = action_rows(admin_conn)
    assert (row["status"], row["http_status"]) == ("failed_permanent", UNPROCESSABLE)
    assert (
        complaint_of(admin_conn, seed.recording_id)["crm_complaint_id"] == fake.complaints[0]["id"]
    )


def test_key_mismatch_without_a_record_fails_visibly(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    fake = FakeCrm()
    seed = _outbox_with_foreign_key_owner(admin_conn, fake, "someone:else")

    outcome = run_sync(app_conn, connect_app, fake)

    assert outcome.outcome is Outcome.PERMANENT
    job = job_row(admin_conn, seed.job_id)
    assert (job["state"], job["last_error_code"]) == ("failed", "crm_key_mismatch")
    (row,) = action_rows(admin_conn)
    assert row["status"] == "failed_permanent"
    assert complaint_of(admin_conn, seed.recording_id)["status"] == "pending"


def test_tenants_sharing_an_external_id_do_not_adopt_each_other(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    demo = seed_sync(admin_conn, tenant="demo", complaint=SUMMARY)
    acme = seed_sync(admin_conn, tenant="acme", complaint="Acme customer was billed twice.")
    fake = FakeCrm()

    for _ in range(2):
        assert run_sync(app_conn, connect_app, fake).outcome is Outcome.OK

    assert sorted(c["call_id"] for c in fake.complaints) == ["acme:call_001", "demo:call_001"]
    ids = {c["call_id"]: c["id"] for c in fake.complaints}
    assert complaint_of(admin_conn, demo.recording_id)["crm_complaint_id"] == ids["demo:call_001"]
    assert complaint_of(admin_conn, acme.recording_id)["crm_complaint_id"] == ids["acme:call_001"]
    assert len({r["idempotency_key"] for r in action_rows(admin_conn)}) == TWO_TENANTS


def test_missing_extraction_is_permanent(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn]
) -> None:
    recording = insert_recording(admin_conn, "demo", "call_001")
    job = insert_job(admin_conn, "demo", recording, step="crm_sync")

    outcome = run_sync(app_conn, connect_app, FakeCrm())

    assert outcome.outcome is Outcome.PERMANENT
    assert job_row(admin_conn, job)["last_error_code"] == "extraction_missing"


def test_reprocess_crm_failure_does_not_call_stt(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    tmp_path: Path,
    cli_env: str,
) -> None:
    ing = _ingest(app_conn, admin_conn, tmp_path)
    prepared_stt, names = ing["stt"], FakeNameDetector()
    extractor = FakeIntentExtractor([reply(meeting("asap"), complaint=True)])
    fake = FakeCrm()
    fake.advertise("2027-03-05T08:58:00+03:00", "2027-03-05T09:58:00+03:00")  # POST refuses it
    client = make_client(fake)
    registry: dict[Step, StepHandler] = {
        Step.TRANSCRIBE: transcribe_step(prepared_stt, ing["base_dir"]),
        Step.MASK: MaskStep(names, fixed_cipher()),
        Step.EXTRACT: ExtractStep(extractor),
        Step.CRM_SYNC: CrmSyncStep(client),
    }
    job_id = ing["job"]

    outcomes = [run_registry(app_conn, connect_app, registry).outcome for _ in range(4)]

    assert outcomes == [Outcome.OK, Outcome.OK, Outcome.OK, Outcome.PERMANENT]
    job = job_row(admin_conn, job_id)
    assert (job["step"], job["state"], job["last_error_code"]) == ("crm_sync", "failed", "http_422")
    calls = (prepared_stt.call_count(), names.call_count(), extractor.call_count())
    assert calls[0] == 1
    fake.clear_advertised()
    assert run_cli(["reprocess", "demo", "call_001"]) == EXIT_OK

    healed = run_registry(app_conn, connect_app, registry)

    assert healed.outcome is Outcome.OK
    assert job_row(admin_conn, job_id)["state"] == "done"
    assert (prepared_stt.call_count(), names.call_count(), extractor.call_count()) == calls
    assert (len(fake.complaints), len(fake.bookings)) == (1, 1)
    assert sorted((r["kind"], r["status"]) for r in action_rows(admin_conn)) == [
        ("booking", "failed_permanent"),
        ("booking", "succeeded"),
        ("complaint", "succeeded"),
    ]
    client.close()


def _ingest(app: Conn, admin: Conn, tmp_path: Path) -> dict[str, Any]:
    from tests.integration.transcribe_fixtures import ingest_files  # noqa: PLC0415
    from voxrelay.stt.fake import FakeSTT  # noqa: PLC0415

    ing = ingest_files(app, admin, tmp_path, {"call_001": default_wav()})
    return {"stt": FakeSTT(), "base_dir": ing.base_dir, "job": ing.jobs["call_001"]}


def test_crm_logs_have_no_text(
    admin_conn: Conn,
    app_conn: Conn,
    connect_app: Callable[[], Conn],
    log_probe: LogProbe,
) -> None:
    seed = seed_sync(admin_conn, complaint=SUMMARY, meeting=EXACT_0310_10)
    fake = FakeCrm()
    fake.script("POST /complaints", "500", "429", None)
    fake.script("POST /bookings", "lost")

    assert run_sync(app_conn, connect_app, fake).outcome is Outcome.OK

    needles = [
        SUMMARY,
        NOTE_0310_10,
        *(row["idempotency_key"] for row in action_rows(admin_conn)),
        *(record["id"] for record in [*fake.complaints, *fake.bookings]),
        "Requested",
    ]
    assert len(needles) >= EXPECTED_NEEDLES
    assert leaked(log_probe.dump(), needles) == []
    assert leaked(job_json(admin_conn, seed.job_id), needles) == []
    assert re.search(r"\b(bk|cp)_[0-9a-f]{10}\b", log_probe.dump()) is None
    crm_records = [r for r in log_probe.records if str(r.msg).startswith("crm.")]
    assert crm_records
    for record in crm_records:
        assert getattr(record, "recording_id") == str(seed.recording_id)  # noqa: B009
        assert getattr(record, "attempt") == 1  # noqa: B009
