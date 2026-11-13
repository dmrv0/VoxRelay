"""Task 7.1: seed data and request helpers for the read-API tests (synthetic, fictional only).

Two tenants with overlapping external ids (`call_001` exists in both) so that a leak between
tenants is visible in the data. The raw transcript of every row is really sealed under a sentinel
string and a recognisable key id, so a response that reached a raw column would show it.
"""

import base64
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final
from uuid import UUID

from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from tests.integration.extract_fixtures import insert_complaint
from tests.integration.meetings_fixtures import insert_extraction, insert_meeting
from tests.integration.queue_fixtures import insert_job
from tests.integration.sqlutil import Conn, insert_recording
from tests.integration.transcribe_fixtures import fixed_cipher, insert_transcript
from tests.mask_data import current_masker_version
from voxrelay.crypto import transcript_aad

SENTINEL: Final = "SENTETIKHAMMETINQX"  # letters only: cannot occur by chance in a UUID
RAW_KEY_ID: Final = "kid-sentinelqx"
MASKED: Final = "[NAME] aradı"
ACME_MASKED: Final = "Acme maskeli metin [NAME]"
ACME_ONLY_MASKED: Final = "Yalnizca acme maskeli metin"
SUMMARY: Final = "Customer was billed twice."
ACME_SUMMARY: Final = "Acme customer asks for a refund."
STATUS_MESSAGE: Final = "synthetic status message"
MASKED_AT: Final = datetime.fromisoformat("2027-03-05T09:30:00+03:00")
BOOKED_SLOT: Final = datetime.fromisoformat("2027-03-10T10:00:00+03:00")
VOXRELAY_IDS: Final = ("call_001", "call_002", "call_003", "call_004", "call_005")
ACME_IDS: Final = ("acme_only", "call_001")
FORBIDDEN_KEYS: Final = frozenset(
    {
        "tenant_id",
        "recording_id",
        "id",
        "file_path",
        "audio_sha256",
        "size_bytes",
        "lease_token",
        "lease_until",
        "locked_by",
        "last_error_message",
        "tried_slots",
        "raw_ciphertext",
        "raw_nonce",
        "key_id",
        "masked_text",
        "segments_masked",
        "idempotency_key",
        "request_json",
    }
)
# `httpx.Response` or `httpx2.Response`, whichever HTTP stack starlette's TestClient uses.
ApiResponse = Any
UUID_PATTERN: Final = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


def auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def walk_keys(value: Any) -> set[str]:
    """Every object key anywhere inside a decoded JSON value."""
    if isinstance(value, dict):
        found = set(value)
        for item in value.values():
            found |= walk_keys(item)
        return found
    if isinstance(value, list):
        return set().union(*(walk_keys(item) for item in value)) if value else set()
    return set()


def seed_transcript(
    admin: Conn, tenant: str, recording: UUID, masked: str | None, *, version: bool = True
) -> None:
    """A transcript whose raw text is sealed under SENTINEL; `masked=None` leaves it unmasked."""
    sealed = fixed_cipher(RAW_KEY_ID).seal(SENTINEL.encode(), transcript_aad(tenant, recording))
    segments = [{"start_s": 0.0, "end_s": 3.0, "text": masked}] if masked is not None else None
    insert_transcript(
        admin,
        tenant,
        recording,
        raw_ciphertext=sealed.ciphertext,
        raw_nonce=sealed.nonce,
        key_id=sealed.key_id,
        masked_text=masked,
        segments_masked=Jsonb(segments) if segments is not None else None,
        masked_at=MASKED_AT if masked is not None else None,
        masker_version=current_masker_version() if masked is not None and version else None,
    )


def raw_fragments(admin: Conn) -> list[str]:
    """Every textual form of the sealed raw columns a leaking response could contain."""
    rows = admin.execute("SELECT raw_ciphertext, raw_nonce FROM transcripts").fetchall()
    found = [SENTINEL, RAW_KEY_ID]
    for ciphertext, nonce in rows:
        for blob in (bytes(ciphertext), bytes(nonce)):
            found.append(blob.hex())
            found.append(base64.b64encode(blob).decode("ascii"))
            found.append(base64.urlsafe_b64encode(blob).decode("ascii"))
    return found


def _masked_recording(admin: Conn, tenant: str, external_id: str, text: str) -> UUID:
    recording = insert_recording(admin, tenant, external_id)
    seed_transcript(admin, tenant, recording, text)
    insert_extraction(admin, tenant, recording)
    return recording


def seed_world(admin: Conn) -> None:
    """The fixture of every API test: see the module docstring and the per-row comments."""
    first = _masked_recording(admin, "demo", "call_001", MASKED)  # done, booked, complaint
    insert_job(admin, "demo", first, step="done", state="done")
    insert_meeting(
        admin,
        "demo",
        first,
        status="booked",
        booked_slot_start=BOOKED_SLOT,
        crm_booking_id="bk-1",
        requested_phrase="[DATE] saat dörtte",
    )
    insert_complaint(
        admin, "demo", first, summary=SUMMARY, status="created", crm_complaint_id="c-1"
    )
    insert_recording(admin, "demo", "call_002")  # no job, no transcript
    third = insert_recording(admin, "demo", "call_003")  # failed at transcribe
    insert_job(
        admin,
        "demo",
        third,
        state="failed",
        attempts=3,
        last_error=("permanent", "audio_truncated", STATUS_MESSAGE),
    )
    fourth = insert_recording(admin, "demo", "call_004")  # raw only: not masked yet
    seed_transcript(admin, "demo", fourth, None)
    insert_job(admin, "demo", fourth, step="mask")
    fifth = insert_recording(admin, "demo", "call_005")  # running (lease columns must not show)
    insert_job(admin, "demo", fifth, step="extract", state="running", attempts=1)
    acme = _masked_recording(admin, "acme", "call_001", ACME_MASKED)
    insert_job(
        admin, "acme", acme, step="mask", state="failed", last_error=("permanent", "http_422", None)
    )
    insert_complaint(admin, "acme", acme, summary=ACME_SUMMARY)
    _masked_recording(admin, "acme", "acme_only", ACME_ONLY_MASKED)


@dataclass(frozen=True)
class Keys:
    demo: str
    acme: str


def every_response(client: TestClient, key: str) -> list[ApiResponse]:
    """GET every route the key's tenant can reach, plus every id of both tenants."""
    paths = ["/recordings", "/meetings", "/complaints"]
    for external_id in sorted({*VOXRELAY_IDS, *ACME_IDS}):
        paths += [f"/recordings/{external_id}", f"/recordings/{external_id}/transcript"]
    return [client.get(path, headers=auth(key)) for path in paths]
