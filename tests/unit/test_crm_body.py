"""Task 6.2: canonical request bodies and deterministic idempotency keys (pure, `crm.body`).

Bodies are frozen as bytes before the first POST and resent verbatim, so the exact bytes are
the contract: sorted keys, compact separators, UTF-8 with no escaping. Everything is fictional.
"""

import hashlib
import json
import re
from datetime import UTC, datetime
from typing import Any

from hypothesis import given
from hypothesis import strategies as st

from voxrelay.crm.body import (
    booking_body,
    call_id,
    canonical_json,
    complaint_body,
    idempotency_key,
)

NOTE = "Requested 2027-03-09 16:00 (Europe/Istanbul)"
SLOT = datetime.fromisoformat("2027-03-10T10:00:00+03:00")
REQUESTED = datetime.fromisoformat("2027-03-09T16:00:00+03:00")
SLOT_TEXT = "2027-03-10T10:00:00+03:00"
KEY_RE = re.compile(r"^vxr-[0-9a-f]{32}\Z")


def _expected_key(*parts: Any) -> str:
    text = json.dumps(list(parts), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "vxr-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def test_canonical_json_exact_bytes() -> None:
    body = booking_body("demo:call_004", SLOT, REQUESTED, NOTE)

    assert body == (
        b'{"call_id":"demo:call_004","note":"Requested 2027-03-09 16:00 (Europe/Istanbul)",'
        b'"requested_start":"2027-03-09T16:00:00+03:00","slot_start":"2027-03-10T10:00:00+03:00"}'
    )
    assert isinstance(body, bytes)


def test_canonical_json_sorts_keys_and_is_compact_utf8() -> None:
    assert canonical_json({"b": 1, "a": [1, 2], "c": None}) == b'{"a":[1,2],"b":1,"c":null}'
    assert canonical_json({"note": "ışık ŞÖĞÜ"}) == '{"note":"ışık ŞÖĞÜ"}'.encode()
    assert b"\\u" not in canonical_json({"note": "ı ş ğ"})  # never ASCII-escaped


def test_complaint_body_exact_bytes_keep_turkish_letters_unescaped() -> None:
    summary = "Müşteri ı ş ğ: billed twice"

    body = complaint_body("demo:call_004", summary)

    assert body == f'{{"call_id":"demo:call_004","summary":"{summary}"}}'.encode()
    assert json.loads(body) == {"call_id": "demo:call_004", "summary": summary}


def test_booking_body_formats_any_zone_as_istanbul_and_asap_is_null() -> None:
    slot_utc = datetime(2027, 3, 10, 7, 0, tzinfo=UTC)

    body = booking_body("demo:call_004", slot_utc, None, "Requested as soon as possible")

    assert json.loads(body) == {
        "call_id": "demo:call_004",
        "note": "Requested as soon as possible",
        "requested_start": None,
        "slot_start": SLOT_TEXT,
    }
    assert b'"requested_start":null' in body


def test_booking_body_for_a_window_carries_the_window_start() -> None:
    window_start = datetime.fromisoformat("2027-03-08T00:00:00+03:00")

    body = booking_body("demo:call_004", SLOT, window_start, "Requested window")

    assert json.loads(body)["requested_start"] == "2027-03-08T00:00:00+03:00"


def test_bodies_are_deterministic_and_carry_nothing_else() -> None:
    first = booking_body("demo:call_004", SLOT, REQUESTED, NOTE)
    second = booking_body("demo:call_004", SLOT, REQUESTED, NOTE)

    assert first == second
    assert set(json.loads(first)) == {"call_id", "note", "requested_start", "slot_start"}
    assert set(json.loads(complaint_body("demo:call_004", "s"))) == {"call_id", "summary"}


def test_call_id_is_tenant_prefixed() -> None:
    # DECISION 62-1: acme also has a call_001 and both tenants share one CRM.
    assert call_id("demo", "call_004") == "demo:call_004"
    assert call_id("acme", "call_001") == "acme:call_001"
    assert call_id("demo", "call_001") != call_id("acme", "call_001")


def test_idempotency_key_format_and_inputs() -> None:
    base = ("demo", "call_004", "booking", SLOT_TEXT)

    key = idempotency_key(*base)

    assert KEY_RE.match(key)
    assert key == idempotency_key(*base)
    assert key == _expected_key(*base)  # sha256 of the canonical JSON array, first 32 hex digits
    others = [
        idempotency_key("acme", "call_004", "booking", SLOT_TEXT),
        idempotency_key("demo", "call_005", "booking", SLOT_TEXT),
        idempotency_key("demo", "call_004", "complaint", SLOT_TEXT),
        idempotency_key("demo", "call_004", "booking", "2027-03-10T11:00:00+03:00"),
        idempotency_key("demo", "call_004", "booking", None),
    ]
    assert len({key, *others}) == len(others) + 1


def test_complaint_key_has_no_slot() -> None:
    key = idempotency_key("demo", "call_004", "complaint", None)

    assert KEY_RE.match(key)
    assert key == _expected_key("demo", "call_004", "complaint", None)


def test_key_inputs_cannot_collide_across_separators() -> None:
    # A JSON array has no separator ambiguity, unlike "a|b" + "c" versus "a" + "b|c".
    pairs = [
        (("a|b", "c"), ("a", "b|c")),
        (("ab", "c"), ("a", "bc")),
        (("a", 'b","c'), ('a","b', "c")),
    ]
    for left, right in pairs:
        assert idempotency_key(left[0], left[1], "complaint", None) != idempotency_key(
            right[0], right[1], "complaint", None
        )


@given(st.dictionaries(st.text(max_size=8), st.text(max_size=20), max_size=6))
def test_canonical_json_round_trips_and_is_order_independent(data: dict[str, str]) -> None:
    reordered = dict(reversed(list(data.items())))

    assert json.loads(canonical_json(data)) == data
    assert canonical_json(data) == canonical_json(reordered)
