"""Task 7.1: the API's server wiring (connector from the environment, unexpected errors), no DB."""

import logging
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from voxrelay.api import app as api_app
from voxrelay.api.app import create_app

HTTP_OK = 200
HTTP_SERVER_ERROR = 500
HTTP_UNAUTHORIZED = 401
HTTP_UNAVAILABLE = 503
PASSWORD = "unit-test-password-sentinelqx"  # noqa: S105 - a fake
VALID_HEADER = {"Authorization": "Bearer vxr_x"}
HEADER_BYTES = 10 * 1024


def _client(connect: Any = None) -> TestClient:
    return TestClient(create_app(connect=connect), raise_server_exceptions=False)


def test_the_default_connector_logs_in_as_voxrelay_api_with_autocommit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []
    configured: list[str] = []

    def fake_connect(dsn: str, **kwargs: Any) -> Any:
        calls.append((dsn, kwargs))
        raise psycopg.OperationalError("down")

    monkeypatch.setenv("API_DB_PASSWORD", PASSWORD)
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    monkeypatch.setattr(psycopg, "connect", fake_connect)
    monkeypatch.setattr(api_app, "configure_logging", configured.append)

    client = _client()
    health = client.get("/health")
    calls_after_health = len(calls)
    down = client.get("/recordings", headers=VALID_HEADER)

    assert health.status_code == HTTP_OK
    assert calls_after_health == 0
    assert configured == ["WARNING"]
    assert down.status_code == HTTP_UNAVAILABLE
    assert down.json() == {"detail": "unavailable"}
    assert len(calls) == 1
    dsn, kwargs = calls[0]
    assert "user=voxrelay_api" in dsn
    assert kwargs["autocommit"] is True
    assert PASSWORD not in down.text


def test_an_unexpected_error_is_a_500_and_is_still_logged_as_a_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def connect() -> Any:
        raise RuntimeError("secret detail that must not be echoed")

    caplog.set_level(logging.INFO, logger="voxrelay")
    response = _client(connect).get("/recordings", headers=VALID_HEADER)

    assert response.status_code == HTTP_SERVER_ERROR
    assert response.json() == {"detail": "internal_error"}
    assert "secret detail" not in response.text
    events = [record for record in caplog.records if record.msg == "api.request"]
    assert [vars(record)["status_code"] for record in events] == [HTTP_SERVER_ERROR]


@pytest.mark.parametrize(
    "header",
    [
        pytest.param(None, id="missing"),
        pytest.param("Bearer", id="scheme-only"),
        pytest.param("Basic abc", id="basic"),
        pytest.param("Bearer abc", id="no-marker"),
        pytest.param("Bearer vxr_a extra", id="trailing-token"),
        pytest.param("Bearer vxr_" + "a" * HEADER_BYTES, id="ten-kilobytes"),
    ],
)
def test_a_missing_or_malformed_key_is_401_without_touching_the_database(
    header: str | None,
) -> None:
    connects: list[int] = []

    def connect() -> Any:
        connects.append(1)
        raise psycopg.OperationalError("down")

    headers = {} if header is None else {"Authorization": header}
    response = _client(connect).get("/recordings", headers=headers)

    assert response.status_code == HTTP_UNAUTHORIZED
    assert response.json() == {"detail": "unauthorized"}
    assert connects == []


class _Marker(Exception):
    pass


def _failing_connect(error: Exception) -> Any:
    def connect() -> Any:
        raise error

    return connect


def test_a_database_failure_is_logged_by_class_only(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="voxrelay")
    error = psycopg.OperationalError("host=db password=sentinelqx")

    response = _client(_failing_connect(error)).get("/recordings", headers=VALID_HEADER)

    assert response.status_code == HTTP_UNAVAILABLE
    events = [record for record in caplog.records if record.msg == "api.db_error"]
    assert [vars(record)["error_class"] for record in events] == ["OperationalError"]
    assert "sentinelqx" not in caplog.text


def test_a_non_connection_database_error_is_a_500_not_a_503(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="voxrelay")
    error = psycopg.errors.UndefinedTable("relation sentinelqx does not exist")

    response = _client(_failing_connect(error)).get("/recordings", headers=VALID_HEADER)

    assert response.status_code == HTTP_SERVER_ERROR
    assert response.json() == {"detail": "internal_error"}
    assert "sentinelqx" not in response.text + caplog.text
    events = [record for record in caplog.records if record.msg == "api.db_error"]
    assert [vars(record)["error_class"] for record in events] == ["UndefinedTable"]


def test_any_other_exception_is_a_json_500_that_echoes_nothing() -> None:
    response = _client(_failing_connect(_Marker("sentinelqx"))).get(
        "/recordings", headers=VALID_HEADER
    )

    assert response.status_code == HTTP_SERVER_ERROR
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"detail": "internal_error"}
