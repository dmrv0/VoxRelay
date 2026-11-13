"""Task 7.1: the tenant-scoped read API (`voxrelay.api.app.create_app`) against a real database.

Seeds through the admin connection; keys come from `create_api_key`. Every request goes through
FastAPI's `TestClient` into an app that connects as `voxrelay_api`. FastAPI is not installed before
the builder runs `uv add fastapi`: collection fails on the import, which is the expected RED.
"""

import io
import json
import logging
import re
from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Any, ClassVar

import psycopg
import pytest
from fastapi.testclient import TestClient

from tests.integration.api_fixtures import (
    ACME_IDS,
    ACME_MASKED,
    ACME_ONLY_MASKED,
    ACME_SUMMARY,
    FORBIDDEN_KEYS,
    MASKED,
    SENTINEL,
    STATUS_MESSAGE,
    SUMMARY,
    UUID_PATTERN,
    VOXRELAY_IDS,
    ApiResponse,
    Keys,
    auth,
    every_response,
    raw_fragments,
    seed_world,
    walk_keys,
)
from tests.integration.probes import LogProbe, leaked
from tests.integration.sqlutil import Conn, scalar
from voxrelay.api.app import create_app
from voxrelay.apikeys import PREFIX_LENGTH, create_api_key, generate_api_key, hash_api_key
from voxrelay.config import Settings
from voxrelay.logging import configure_logging

pytestmark = pytest.mark.db

HTTP_OK = 200
HTTP_UNAUTHORIZED = 401
HTTP_NOT_FOUND = 404
HTTP_METHOD_NOT_ALLOWED = 405
HTTP_UNAVAILABLE = 503
UNAUTHORIZED = {"detail": "unauthorized"}
NOT_FOUND = {"detail": "not_found"}
RECORDING_KEYS = {
    "external_id",
    "recorded_at",
    "language",
    "channel",
    "duration_s",
    "transcript_masked",
    "status",
}
STATUS_KEYS = {
    "step",
    "state",
    "attempts",
    "rate_limited_waits",
    "last_error_class",
    "last_error_code",
    "next_run_at",
    "updated_at",
}
MEETING_KEYS = {
    "external_id",
    "status",
    "requested_kind",
    "requested_start",
    "requested_end",
    "requested_phrase",
    "note",
    "booked_slot_start",
    "crm_booking_id",
    "follow_up_reason",
    "updated_at",
}
COMPLAINT_KEYS = {
    "external_id",
    "summary",
    "status",
    "crm_complaint_id",
    "created_at",
    "updated_at",
}
TRANSCRIPT_KEYS = {
    "external_id",
    "language",
    "duration_s",
    "provider",
    "model",
    "masked_at",
    "text",
    "segments",
}
ISTANBUL = timedelta(hours=3)
AUDIO_SECONDS = 3.0
THREE_ATTEMPTS = 3
HEADER_BYTES = 10 * 1024
LIST_ROUTES = ("/recordings", "/meetings", "/complaints")


@pytest.fixture
def connections() -> Iterator[list[Conn]]:
    """Every connection the app opened (to assert it closes them), closed again at teardown."""
    opened: list[Conn] = []
    yield opened
    for conn in opened:
        if not conn.closed:
            conn.close()


@pytest.fixture
def client(
    settings: Settings, test_database: str, clean_db: None, connections: list[Conn]
) -> TestClient:
    def connect() -> Conn:
        conn = psycopg.connect(settings.api_dsn(test_database), autocommit=True)
        connections.append(conn)
        return conn

    return TestClient(create_app(connect=connect), raise_server_exceptions=False)


@pytest.fixture
def world(admin_conn: Conn, app_conn: Conn) -> Keys:
    seed_world(admin_conn)
    return Keys(
        demo=create_api_key(app_conn, "demo").plaintext,
        acme=create_api_key(app_conn, "acme").plaintext,
    )


def _ids(response: ApiResponse) -> list[str]:
    return [item["external_id"] for item in response.json()["items"]]


def _field(record: logging.LogRecord, name: str) -> Any:
    return vars(record).get(name)


def _is_istanbul(value: str) -> bool:
    parsed = datetime.fromisoformat(value)
    return value.endswith("+03:00") and parsed.utcoffset() == ISTANBUL


# --- authentication -------------------------------------------------------------------------


def _unauthorized_responses(client: TestClient, key: str | None) -> list[ApiResponse]:
    headers = {} if key is None else auth(key)
    paths = ["/recordings", "/recordings/call_001", "/recordings/call_001/transcript"]
    paths += ["/meetings", "/complaints"]
    return [client.get(path, headers=headers) for path in paths]


def _assert_unauthorized(responses: list[ApiResponse]) -> None:
    for response in responses:
        assert response.status_code == HTTP_UNAUTHORIZED, response.request.url
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json() == UNAUTHORIZED


def test_missing_key_401(client: TestClient, world: Keys) -> None:
    _assert_unauthorized(_unauthorized_responses(client, None))


def test_unknown_key_401(client: TestClient, world: Keys) -> None:
    never_stored = generate_api_key().plaintext

    _assert_unauthorized(_unauthorized_responses(client, never_stored))


def test_revoked_key_401(client: TestClient, world: Keys, admin_conn: Conn) -> None:
    before = client.get("/recordings", headers=auth(world.demo))
    admin_conn.execute(
        "UPDATE api_keys SET revoked_at = now() WHERE key_hash = %s", (hash_api_key(world.demo),)
    )

    assert before.status_code == HTTP_OK
    _assert_unauthorized(_unauthorized_responses(client, world.demo))


def test_the_three_401_bodies_are_identical(
    client: TestClient, world: Keys, admin_conn: Conn
) -> None:
    admin_conn.execute(
        "UPDATE api_keys SET revoked_at = now() WHERE key_hash = %s", (hash_api_key(world.acme),)
    )
    bodies = {
        client.get("/recordings").content,
        client.get("/recordings", headers=auth(generate_api_key().plaintext)).content,
        client.get("/recordings", headers=auth(world.acme)).content,
    }

    assert len(bodies) == 1
    assert json.loads(bodies.pop()) == UNAUTHORIZED


@pytest.mark.parametrize(
    "header",
    [
        pytest.param("Bearer", id="scheme-only"),
        pytest.param("Basic abc", id="basic"),
        pytest.param("Bearer abc", id="no-marker"),
        pytest.param("Bearer  vxr_a", id="two-spaces"),
        pytest.param("Bearer vxr_a extra", id="trailing-token"),
        pytest.param("Bearer " + "vxr_" + "a" * HEADER_BYTES, id="ten-kilobytes"),
        pytest.param("Bearer vxr_ğa".encode(), id="non-ascii"),
    ],
)
def test_malformed_authorization_header_401(
    client: TestClient, world: Keys, header: str | bytes
) -> None:
    for path in ("/recordings", "/meetings", "/complaints", "/recordings/call_001/transcript"):
        response = client.get(path, headers={"Authorization": header})

        assert response.status_code == HTTP_UNAUTHORIZED, path
        assert response.json() == UNAUTHORIZED
        assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("variant", ["lower", "trailing-newline", "double-space"])
def test_header_variants_of_a_real_key(client: TestClient, world: Keys, variant: str) -> None:
    value = {
        "lower": f"bearer {world.demo}",
        "trailing-newline": f"Bearer {world.demo}\n",
        "double-space": f"Bearer  {world.demo}",
    }[variant]

    response = client.get("/recordings", headers={"Authorization": value})

    assert response.status_code == (HTTP_OK if variant == "lower" else HTTP_UNAUTHORIZED)


def test_health_needs_no_key_and_no_database() -> None:
    def connect() -> Conn:
        raise AssertionError("/health must not touch the database")

    response = TestClient(create_app(connect=connect)).get("/health")

    assert response.status_code == HTTP_OK
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("path", ["/openapi.json", "/docs", "/redoc", "/", "/metrics"])
def test_only_health_is_public(client: TestClient, world: Keys, path: str) -> None:
    response = client.get(path)

    assert response.status_code in {HTTP_UNAUTHORIZED, HTTP_NOT_FOUND}
    assert "openapi" not in response.text.lower()


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
def test_the_api_has_no_write_routes(
    client: TestClient, world: Keys, admin_conn: Conn, method: str
) -> None:
    before = scalar(admin_conn, "SELECT count(*) FROM recordings")
    for path in ("/recordings", "/recordings/call_001", "/meetings", "/complaints"):
        response = client.request(method, path, headers=auth(world.demo), json={"x": 1})

        assert response.status_code == HTTP_METHOD_NOT_ALLOWED, path
    assert scalar(admin_conn, "SELECT count(*) FROM recordings") == before


# --- tenancy --------------------------------------------------------------------------------


def test_api_tenant_from_key_only(client: TestClient, world: Keys) -> None:
    demo = client.get("/recordings", headers=auth(world.demo))
    acme = client.get("/recordings", headers=auth(world.acme))

    assert _ids(demo) == list(VOXRELAY_IDS)
    assert _ids(acme) == sorted(ACME_IDS)
    assert _ids(client.get("/complaints", headers=auth(world.demo))) == ["call_001"]
    assert _ids(client.get("/meetings", headers=auth(world.acme))) == []
    summaries = [
        i["summary"] for i in client.get("/complaints", headers=auth(world.acme)).json()["items"]
    ]
    assert summaries == [ACME_SUMMARY]


def test_same_external_id_in_both_tenants_shows_each_its_own_data(
    client: TestClient, world: Keys
) -> None:
    demo = client.get("/recordings/call_001", headers=auth(world.demo)).json()
    acme = client.get("/recordings/call_001", headers=auth(world.acme)).json()
    demo_text = client.get("/recordings/call_001/transcript", headers=auth(world.demo)).json()
    acme_text = client.get("/recordings/call_001/transcript", headers=auth(world.acme)).json()

    assert demo["status"]["state"] == "done"
    assert acme["status"]["state"] == "failed"
    assert acme["status"]["step"] == "mask"
    assert demo["meeting"] is not None
    assert acme["meeting"] is None
    assert demo_text["text"] == MASKED
    assert acme_text["text"] == ACME_MASKED


@pytest.mark.parametrize(
    "route", [*LIST_ROUTES, "/recordings/call_001", "/recordings/call_001/transcript"]
)
def test_api_ignores_tenant_param(client: TestClient, world: Keys, route: str) -> None:
    baseline = client.get(route, headers=auth(world.demo))
    with_query = client.get(route, params={"tenant_id": "acme"}, headers=auth(world.demo))
    with_header = client.get(route, headers={**auth(world.demo), "X-Tenant-Id": "acme"})
    with_both = client.get(
        route,
        params={"tenant_id": "acme", "tenant": "acme"},
        headers={**auth(world.demo), "X-Tenant-Id": "acme", "X-Tenant": "acme"},
    )

    assert baseline.status_code == HTTP_OK
    for other in (with_query, with_header, with_both):
        assert other.status_code == HTTP_OK
        assert other.json() == baseline.json()


def test_api_ignores_tenant_param_for_an_unknown_tenant_value(
    client: TestClient, world: Keys
) -> None:
    response = client.get(
        "/recordings",
        params={"tenant_id": "ghost"},
        headers={**auth(world.demo), "X-Tenant-Id": "ghost"},
    )

    assert response.status_code == HTTP_OK
    assert _ids(response) == list(VOXRELAY_IDS)


@pytest.mark.parametrize("suffix", ["", "/transcript"])
def test_cross_tenant_404(client: TestClient, world: Keys, suffix: str) -> None:
    other_tenant = client.get(f"/recordings/acme_only{suffix}", headers=auth(world.demo))
    nonexistent = client.get(f"/recordings/does_not_exist{suffix}", headers=auth(world.demo))
    own_view = client.get(f"/recordings/acme_only{suffix}", headers=auth(world.acme))

    assert own_view.status_code == HTTP_OK
    assert other_tenant.status_code == HTTP_NOT_FOUND
    assert other_tenant.json() == NOT_FOUND
    assert other_tenant.content == nonexistent.content
    assert other_tenant.headers["content-type"] == nonexistent.headers["content-type"]
    assert other_tenant.headers.get("content-length") == nonexistent.headers.get("content-length")


def test_a_tenant_with_zero_recordings_gets_empty_lists(
    client: TestClient, world: Keys, admin_conn: Conn, app_conn: Conn
) -> None:
    admin_conn.execute("INSERT INTO tenants (id, name) VALUES ('zeta', 'Zeta Test')")
    key = create_api_key(app_conn, "zeta").plaintext

    for route in LIST_ROUTES:
        response = client.get(route, headers=auth(key))
        assert response.status_code == HTTP_OK, route
        assert response.json() == {"items": []}
    assert client.get("/recordings/call_001", headers=auth(key)).json() == NOT_FOUND


# --- route shapes ---------------------------------------------------------------------------


def test_recordings_list_shape_and_order(client: TestClient, world: Keys) -> None:
    items = client.get("/recordings", headers=auth(world.demo)).json()["items"]

    assert [item["external_id"] for item in items] == sorted(VOXRELAY_IDS)
    for item in items:
        assert set(item) == RECORDING_KEYS
        assert set(item["status"]) == STATUS_KEYS
        assert item["language"] == "tr"
        assert item["channel"] == "phone"
        assert item["recorded_at"] == "2027-03-05T08:55:00+03:00"
    flags = {item["external_id"]: item["transcript_masked"] for item in items}
    assert flags == {
        "call_001": True,
        "call_002": False,
        "call_003": False,
        "call_004": False,  # a raw-only transcript is not a masked one
        "call_005": False,
    }
    assert items[0]["duration_s"] == AUDIO_SECONDS
    assert items[1]["duration_s"] is None


def test_recording_detail_has_meeting_and_complaint(client: TestClient, world: Keys) -> None:
    detail = client.get("/recordings/call_001", headers=auth(world.demo)).json()
    bare = client.get("/recordings/call_002", headers=auth(world.demo)).json()

    assert set(detail) == RECORDING_KEYS | {"meeting", "complaint"}
    assert detail["meeting"]["status"] == "booked"
    assert detail["meeting"]["crm_booking_id"] == "bk-1"
    assert detail["meeting"]["booked_slot_start"] == "2027-03-10T10:00:00+03:00"
    assert detail["complaint"]["summary"] == SUMMARY
    assert detail["complaint"]["status"] == "created"
    assert detail["complaint"]["crm_complaint_id"] == "c-1"
    assert bare["meeting"] is None
    assert bare["complaint"] is None


def test_transcript_masked_only(client: TestClient, world: Keys, admin_conn: Conn) -> None:
    response = client.get("/recordings/call_001/transcript", headers=auth(world.demo))
    body = response.json()

    assert response.status_code == HTTP_OK
    assert set(body) == TRANSCRIPT_KEYS
    assert body["external_id"] == "call_001"
    assert body["text"] == MASKED
    assert body["segments"] == [{"start_s": 0.0, "end_s": AUDIO_SECONDS, "text": MASKED}]
    assert body["language"] == "tr"
    assert body["duration_s"] == AUDIO_SECONDS
    assert (body["provider"], body["model"]) == ("fake", "fake-stt-1")
    assert _is_istanbul(body["masked_at"])
    fragments = raw_fragments(admin_conn)
    for response_ in every_response(client, world.demo) + every_response(client, world.acme):
        assert leaked(response_.text, fragments) == [], response_.request.url
        assert not {"raw_ciphertext", "raw_nonce", "key_id"} & walk_keys(response_.json())


def test_transcript_not_masked_404(client: TestClient, world: Keys) -> None:
    raw_only = client.get("/recordings/call_004/transcript", headers=auth(world.demo))
    no_row = client.get("/recordings/call_002/transcript", headers=auth(world.demo))

    for response in (raw_only, no_row):
        assert response.status_code == HTTP_NOT_FOUND
        assert response.json() == {"detail": "transcript_not_available"}
    assert SENTINEL not in raw_only.text


def test_recording_without_job_shows_no_job(client: TestClient, world: Keys) -> None:
    status = client.get("/recordings/call_002", headers=auth(world.demo)).json()["status"]

    assert set(status) == STATUS_KEYS
    assert status["state"] == "no_job"
    assert status["attempts"] == 0
    assert status["rate_limited_waits"] == 0
    for field in ("step", "last_error_class", "last_error_code", "next_run_at", "updated_at"):
        assert status[field] is None, field


def test_status_fields(client: TestClient, world: Keys) -> None:
    failed = client.get("/recordings/call_003", headers=auth(world.demo))
    running = client.get("/recordings/call_005", headers=auth(world.demo))
    status = failed.json()["status"]

    assert set(status) == STATUS_KEYS
    assert status["state"] == "failed"
    assert status["step"] == "transcribe"
    assert status["attempts"] == THREE_ATTEMPTS
    assert status["last_error_class"] == "permanent"
    assert status["last_error_code"] == "audio_truncated"
    assert _is_istanbul(status["next_run_at"])
    assert _is_istanbul(status["updated_at"])
    assert running.json()["status"]["state"] == "running"
    for response in (failed, running):
        assert not {"locked_by", "lease_token", "lease_until"} & walk_keys(response.json())
        assert "w-seed" not in response.text
        assert STATUS_MESSAGE not in response.text


def test_meetings_and_complaints_shapes(client: TestClient, world: Keys) -> None:
    meetings = client.get("/meetings", headers=auth(world.demo)).json()["items"]
    complaints = client.get("/complaints", headers=auth(world.demo)).json()["items"]

    assert len(meetings) == 1
    meeting = meetings[0]
    assert set(meeting) == MEETING_KEYS
    assert meeting["external_id"] == "call_001"
    assert meeting["status"] == "booked"
    assert meeting["requested_kind"] == "exact"
    assert meeting["requested_start"] == "2027-03-09T16:00:00+03:00"
    assert meeting["requested_end"] is None
    assert meeting["requested_phrase"] == "[DATE] saat dörtte"
    assert meeting["note"] == "Requested 2027-03-09 16:00 (Europe/Istanbul)"
    assert meeting["booked_slot_start"] == "2027-03-10T10:00:00+03:00"
    assert meeting["crm_booking_id"] == "bk-1"
    assert meeting["follow_up_reason"] is None
    assert _is_istanbul(meeting["updated_at"])
    assert len(complaints) == 1
    complaint = complaints[0]
    assert set(complaint) == COMPLAINT_KEYS
    assert complaint["external_id"] == "call_001"
    assert complaint["summary"] == SUMMARY
    assert complaint["status"] == "created"
    assert complaint["crm_complaint_id"] == "c-1"
    assert _is_istanbul(complaint["created_at"])
    assert _is_istanbul(complaint["updated_at"])


def test_no_uuid_or_tenant_in_bodies(client: TestClient, world: Keys) -> None:
    for key in (world.demo, world.acme):
        for response in every_response(client, key):
            assert not FORBIDDEN_KEYS & walk_keys(response.json()), response.request.url
            assert re.search(UUID_PATTERN, response.text) is None, response.request.url
            assert "seed/call_" not in response.text
            assert "tenant" not in response.text.lower()


# --- hostile ids and failures ---------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("it%27s", id="quote"),
        pytest.param("%27%3B%20DROP%20TABLE%20recordings%3B--", id="injection"),
        pytest.param("a" * 200, id="two-hundred-chars"),
        pytest.param("a%00b", id="nul-byte"),
        pytest.param("%C4%B0%C5%9F%C4%B1k", id="unicode"),
    ],
)
@pytest.mark.parametrize("suffix", ["", "/transcript"])
def test_hostile_external_id_is_404_not_500(
    client: TestClient, world: Keys, admin_conn: Conn, raw: str, suffix: str
) -> None:
    response = client.get(f"/recordings/{raw}{suffix}", headers=auth(world.demo))

    assert response.status_code == HTTP_NOT_FOUND
    assert response.json() == NOT_FOUND
    assert scalar(admin_conn, "SELECT count(*) FROM recordings") == len(VOXRELAY_IDS) + len(
        ACME_IDS
    )


@pytest.mark.parametrize("raw", ["a/b", "a%2Fb", "..%2F..%2Fetc", "a%2F"])
@pytest.mark.parametrize("suffix", ["", "/transcript"])
def test_external_id_with_a_slash_is_404_not_500(
    client: TestClient, world: Keys, raw: str, suffix: str
) -> None:
    response = client.get(f"/recordings/{raw}{suffix}", headers=auth(world.demo))

    assert response.status_code == HTTP_NOT_FOUND


class _DsnLeakingError(psycopg.OperationalError):
    pass


def test_database_down_is_503_without_the_dsn(world: Keys, log_probe: LogProbe) -> None:
    leak_marker = "dsn-password-sentinelqx"

    def connect() -> Conn:
        raise _DsnLeakingError(
            f"connection to server at host=db user=voxrelay_api password={leak_marker}"
        )

    client = TestClient(create_app(connect=connect), raise_server_exceptions=False)
    response = client.get("/recordings", headers=auth(world.demo))

    assert response.status_code == HTTP_UNAVAILABLE
    assert response.json() == {"detail": "unavailable"}
    assert leaked(response.text + log_probe.dump(), [leak_marker, "voxrelay_api", "host=db"]) == []


def test_every_request_opens_one_connection_and_closes_it(
    client: TestClient, world: Keys, connections: list[Conn]
) -> None:
    requests: list[tuple[str, dict[str, str]]] = [
        ("/recordings", auth(world.demo)),
        ("/recordings/call_001", auth(world.demo)),
        ("/recordings/call_001/transcript", auth(world.demo)),
        ("/recordings/nope", auth(world.demo)),
        ("/meetings", auth(world.demo)),
        ("/complaints", auth(world.demo)),
    ]
    for count, (path, headers) in enumerate(requests, start=1):
        client.get(path, headers=headers)

        assert len(connections) == count, path
        assert connections[-1].closed, path


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="missing"),
        pytest.param({"Authorization": "Bearer abc"}, id="malformed"),
        pytest.param({"Authorization": "Bearer vxr_" + "a" * HEADER_BYTES}, id="ten-kilobytes"),
    ],
)
def test_a_missing_or_malformed_key_never_opens_a_connection(
    client: TestClient, world: Keys, connections: list[Conn], headers: dict[str, str]
) -> None:
    response = client.get("/recordings", headers=headers)

    assert response.status_code == HTTP_UNAUTHORIZED
    assert connections == []


class _StatusRecordingConnection(psycopg.Connection[Any]):
    """Remembers the transaction status it had just before it was closed."""

    status_at_close: ClassVar[list[psycopg.pq.TransactionStatus]] = []

    def close(self) -> None:
        if not self.closed:
            self.status_at_close.append(self.info.transaction_status)
        super().close()


def test_the_app_connects_as_voxrelay_api_and_leaves_no_transaction_open(
    settings: Settings, test_database: str, world: Keys, admin_conn: Conn
) -> None:
    _StatusRecordingConnection.status_at_close.clear()

    def connect() -> Conn:
        return _StatusRecordingConnection.connect(settings.api_dsn(test_database), autocommit=True)

    probe = TestClient(create_app(connect=connect), raise_server_exceptions=False)
    probe.get("/recordings", headers=auth(world.demo))

    assert _StatusRecordingConnection.status_at_close == [psycopg.pq.TransactionStatus.IDLE]
    idle = scalar(
        admin_conn,
        "SELECT count(*) FROM pg_stat_activity WHERE usename = 'voxrelay_api'"
        " AND state = 'idle in transaction'",
    )
    assert idle == 0


# --- logging --------------------------------------------------------------------------------


def test_logs_carry_no_key_or_text(client: TestClient, world: Keys, log_probe: LogProbe) -> None:
    probe_id = "zzprobeextid"
    client.get("/recordings", headers=auth(world.demo))
    client.get("/recordings/call_001/transcript", headers=auth(world.demo))
    client.get("/complaints", headers=auth(world.demo))
    client.get(f"/recordings/{probe_id}", headers=auth(world.demo))
    client.get("/recordings", headers=auth(world.demo.replace("vxr_", "vxr_x", 1)))
    client.get("/recordings")

    dump = log_probe.dump()
    secrets_ = [world.demo, world.demo[:PREFIX_LENGTH], world.demo[4:], world.acme[4:]]
    texts = [MASKED, "aradı", SUMMARY, ACME_SUMMARY, ACME_ONLY_MASKED, probe_id]
    assert leaked(dump, secrets_ + texts) == []
    events = log_probe.by_event("api.request")
    assert len(events) >= 1


def test_api_request_event_has_route_template_status_and_tenant(
    client: TestClient, world: Keys, log_probe: LogProbe
) -> None:
    client.get("/recordings/call_001/transcript", headers=auth(world.demo))
    client.get("/recordings/missing_one", headers=auth(world.acme))
    client.get("/recordings/call_001")

    ok, missing, denied = log_probe.by_event("api.request")[:3]
    assert _field(ok, "route") == "/recordings/{external_id}/transcript"
    assert _field(ok, "status_code") == HTTP_OK
    assert _field(ok, "tenant_id") == "demo"
    assert isinstance(_field(ok, "duration_ms"), int | float)
    assert _field(missing, "route") == "/recordings/{external_id}"
    assert _field(missing, "status_code") == HTTP_NOT_FOUND
    assert _field(missing, "tenant_id") == "acme"
    assert _field(denied, "status_code") == HTTP_UNAUTHORIZED
    assert _field(denied, "tenant_id") is None
    assert "missing_one" not in log_probe.dump()


def test_api_request_event_survives_the_log_allow_list(client: TestClient, world: Keys) -> None:
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)

    client.get("/recordings/call_001", headers=auth(world.demo))
    client.get("/recordings", headers=auth(world.demo))

    lines = [json.loads(line) for line in stream.getvalue().splitlines()]
    requests = [line for line in lines if line["event"] == "api.request"]
    assert [line["route"] for line in requests] == ["/recordings/{external_id}", "/recordings"]
    assert all(line["status_code"] == HTTP_OK and line["tenant_id"] == "demo" for line in requests)
    assert all("duration_ms" in line for line in requests)
    assert not [line for line in lines if line["event"] == "log.invalid_event"]
    assert world.demo not in stream.getvalue()
    assert MASKED not in stream.getvalue()


def test_every_api_error_class_is_a_constant_body(client: TestClient, world: Keys) -> None:
    bodies: list[Any] = [
        client.get("/recordings/x", headers=auth(world.demo)).json(),
        client.get("/recordings/x/transcript", headers=auth(world.demo)).json(),
        client.get("/recordings/call_004/transcript", headers=auth(world.demo)).json(),
        client.get("/recordings").json(),
    ]

    assert bodies == [
        NOT_FOUND,
        NOT_FOUND,
        {"detail": "transcript_not_available"},
        UNAUTHORIZED,
    ]
