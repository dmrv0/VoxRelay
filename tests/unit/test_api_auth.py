"""Task 7.1: pure header parsing and tenant resolution for the read API (no database)."""

from typing import Any, cast

import pytest
from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.api.auth import MAX_KEY_LENGTH, parse_bearer, resolve_tenant
from voxrelay.apikeys import KEY_MARKER, generate_api_key, hash_api_key

MAX_HEADER_BYTES = 10 * 1024
BRIEF_MAX_KEY_LENGTH = 256
KEY = KEY_MARKER + "A" * 43


class _Result:
    def __init__(self, row: tuple[Any, ...] | None) -> None:
        self._row = row

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._row


class _FakeConn:
    """Records every statement; answers the `authenticate_api_key` lookup with `answer`."""

    def __init__(self, answer: str | None = None) -> None:
        self.calls: list[tuple[str, Any]] = []
        self._answer = answer

    def execute(self, query: str, params: Any = None) -> _Result:
        self.calls.append((str(query), params))
        return _Result((self._answer,))


def _conn(fake: _FakeConn) -> Connection[TupleRow]:
    return cast("Connection[TupleRow]", fake)


def test_max_key_length_is_256() -> None:
    assert MAX_KEY_LENGTH == BRIEF_MAX_KEY_LENGTH


@pytest.mark.parametrize("scheme", ["Bearer", "bearer", "BEARER", "bEaReR"])
def test_parse_bearer_accepts_valid(scheme: str) -> None:
    generated = generate_api_key().plaintext

    assert parse_bearer(f"{scheme} {generated}") == generated
    assert parse_bearer(f"{scheme} {KEY}") == KEY


def test_parse_bearer_accepts_a_key_of_exactly_the_maximum_length() -> None:
    key = KEY_MARKER + "a" * (MAX_KEY_LENGTH - len(KEY_MARKER))

    assert len(key) == MAX_KEY_LENGTH
    assert parse_bearer(f"Bearer {key}") == key


@pytest.mark.parametrize(
    "header",
    [
        pytest.param(None, id="none"),
        pytest.param("", id="empty"),
        pytest.param("Bearer", id="scheme-only"),
        pytest.param("Bearer ", id="empty-token"),
        pytest.param(f"Basic {KEY}", id="other-scheme"),
        pytest.param(f"Bearer  {KEY}", id="two-spaces"),
        pytest.param(f"Bearer\t{KEY}", id="tab-separator"),
        pytest.param(f"Bearer {KEY} extra", id="trailing-token"),
        pytest.param("Bearer abc", id="no-marker"),
        pytest.param("Bearer " + "a" * 43, id="marker-missing-same-length"),
        pytest.param(
            f"Bearer {KEY_MARKER}{'a' * (MAX_KEY_LENGTH - len(KEY_MARKER) + 1)}", id="257"
        ),
        pytest.param("Bearer vxr_ağü", id="non-ascii"),
        pytest.param(KEY, id="no-scheme"),
    ],
)
def test_parse_bearer_rejects(header: str | None) -> None:
    assert parse_bearer(header) is None


def test_parse_bearer_rejects_a_ten_kilobyte_header() -> None:
    assert parse_bearer("Bearer " + KEY_MARKER + "a" * MAX_HEADER_BYTES) is None


@pytest.mark.parametrize(
    "header",
    [None, "", "Bearer", "Basic x", f"Bearer  {KEY}", "Bearer abc", "x" * MAX_HEADER_BYTES],
)
def test_resolve_tenant_makes_no_database_call_for_a_bad_header(header: str | None) -> None:
    fake = _FakeConn("demo")

    assert resolve_tenant(_conn(fake), header) is None
    assert fake.calls == []


def test_resolve_tenant_looks_up_the_sha256_of_the_key_only() -> None:
    fake = _FakeConn("demo")

    assert resolve_tenant(_conn(fake), f"Bearer {KEY}") == "demo"

    assert len(fake.calls) == 1
    query, params = fake.calls[0]
    assert "authenticate_api_key" in query
    assert params == (hash_api_key(KEY),)
    assert KEY not in repr(fake.calls)


def test_resolve_tenant_unknown_or_revoked_key_is_none() -> None:
    fake = _FakeConn(None)

    assert resolve_tenant(_conn(fake), f"bearer {KEY}") is None
    assert len(fake.calls) == 1
