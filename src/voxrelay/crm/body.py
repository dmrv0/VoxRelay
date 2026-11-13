"""Canonical CRM request bodies and deterministic idempotency keys (pure, no I/O, no clock).

A body is built once, stored as bytes in the outbox and resent verbatim: the bytes are the
contract, so they are canonical (sorted keys, compact separators, UTF-8 with no escaping) and carry
no timestamp, attempt counter or regenerated text. The key depends only on who and what is booked,
never on the body text, so the same recording and slot always reach the CRM under the same key.
"""

import hashlib
import json
from datetime import datetime
from typing import Any, Final

from voxrelay.scheduling.choose_slot import format_slot_start

_KEY_PREFIX: Final = "vxr-"
_KEY_HEX_CHARS: Final = 32


def canonical_json(obj: Any) -> bytes:
    """Sorted keys, compact separators, UTF-8 (Turkish letters stay unescaped)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def call_id(tenant_id: str, external_id: str) -> str:
    """The CRM's `call_id` for a recording: `<tenant_id>:<external_id>`.

    Two tenants may both have a `call_001` while sharing one CRM, so the tenant is part of it.
    """
    return f"{tenant_id}:{external_id}"


def idempotency_key(tenant_id: str, external_id: str, kind: str, slot_start: str | None) -> str:
    """`vxr-` plus 32 hex digits of the SHA-256 of the canonical JSON array of the four inputs."""
    digest = hashlib.sha256(canonical_json([tenant_id, external_id, kind, slot_start])).hexdigest()
    return _KEY_PREFIX + digest[:_KEY_HEX_CHARS]


def complaint_body(call: str, summary: str) -> bytes:
    """The `POST /complaints` body: the call and the frozen (masked) summary."""
    return canonical_json({"call_id": call, "summary": summary})


def booking_body(
    call: str, slot_start: datetime, requested_start: datetime | None, note: str
) -> bytes:
    """The `POST /bookings` body; times in the CRM's format, `requested_start` null for asap."""
    return canonical_json(
        {
            "call_id": call,
            "note": note,
            "requested_start": None
            if requested_start is None
            else format_slot_start(requested_start),
            "slot_start": format_slot_start(slot_start),
        }
    )
