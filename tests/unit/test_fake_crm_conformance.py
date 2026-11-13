"""Task 6.2: `FakeCrm` answers like the real `crm-mock/server.py` (CHAOS=0, as a subprocess).

The same request sequence goes to both; statuses, the `Idempotent-Replayed` header and the bodies
(ids and timestamps reduced to their shape) must be equal. Skipped where the mock's source is not
part of the tree (the test image mounts it read-only from `./crm-mock`).
"""

import json
import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Final

import httpx
import pytest

from tests.fakes.crm import FakeCrm
from tests.support import REPO_ROOT

SERVER: Final = REPO_ROOT / "crm-mock" / "server.py"
START_TIMEOUT_S: Final = 10.0
HTTP_OK: Final = 200
ID_LENGTH: Final = 13  # `bk_` / `cp_` plus ten hex digits
SLOT: Final = "2027-03-10T10:00:00+03:00"
PREBOOKED: Final = "2027-03-09T16:00:00+03:00"
SLOT_UTC: Final = "2027-03-10T07:00:00+00:00"  # the same instant as SLOT, written in UTC
UNKNOWN: Final = "2027-03-10T10:30:00+03:00"

pytestmark = pytest.mark.skipif(
    not SERVER.is_file(), reason="crm-mock/server.py is not in the tree"
)

Step = tuple[str, str, dict[str, str], bytes]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    return port


@pytest.fixture
def real_mock(tmp_path: Path) -> Iterator[str]:
    port = _free_port()
    env = {
        **os.environ,
        "PORT": str(port),
        "CHAOS": "0",
        "STATE_FILE": str(tmp_path / "state.json"),
    }
    process = subprocess.Popen(  # noqa: S603 - our own interpreter and the mock's source
        [sys.executable, str(SERVER)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + START_TIMEOUT_S
        while True:
            try:
                if httpx.get(f"{base}/health", timeout=1.0).status_code == HTTP_OK:
                    break
            except httpx.TransportError:
                pass
            assert time.monotonic() < deadline, "the real mock did not start"
            time.sleep(0.05)
        yield base
    finally:
        process.terminate()
        process.wait(timeout=5)


def _post(path: str, key: str | None, body: Any) -> Step:
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    return ("POST", path, {"Idempotency-Key": key} if key else {}, raw)


def _sequence() -> list[Step]:
    k1, k2, k3, k4, k5, k6 = (f"vxr-{n}" * 8 for n in "123456")
    booking = {"call_id": "c1", "slot_start": SLOT, "requested_start": None, "note": "n"}
    complaint = {"call_id": "c1", "summary": "Customer was billed twice."}
    return [
        ("GET", "/slots", {}, b""),
        _post("/bookings", None, booking),
        _post("/bookings", k1, b"{not json"),
        _post("/bookings", k1, {"slot_start": SLOT}),
        _post("/bookings", k1, {"call_id": "c1", "slot_start": "2027-03-10T10:00:00"}),  # naive
        _post("/bookings", k1, {"call_id": "c1", "slot_start": "tomorrow"}),
        _post("/bookings", k1, {"call_id": "c1", "slot_start": SLOT, "note": 5}),
        _post("/bookings", k1, [1, 2]),  # not an object
        _post("/bookings", k1, {"call_id": "c1", "slot_start": UNKNOWN}),
        _post("/bookings", k1, booking),
        _post("/bookings", k1, booking),  # replay
        _post("/bookings", k1, {**booking, "note": "other"}),  # key reuse
        _post("/complaints", k1, complaint),  # same key, other path
        _post("/bookings", k2, {**booking, "call_id": "c2"}),  # 409 slot taken
        _post("/bookings", k2, {**booking, "call_id": "c2"}),  # replayed 409
        _post("/bookings", k3, {**booking, "slot_start": PREBOOKED}),  # prebooked 409
        _post("/complaints", k4, {"call_id": "c1"}),
        # the same instant as SLOT, written in UTC
        _post("/bookings", k6, {**booking, "call_id": "c3", "slot_start": SLOT_UTC}),
        _post("/complaints", k4, complaint),
        _post("/complaints", k4, dict(reversed(complaint.items()))),  # same JSON, other order
        _post("/complaints", k5, {**complaint, "summary": ""}),
        ("GET", "/slots", {}, b""),
        ("GET", "/bookings", {}, b""),
        ("GET", "/complaints", {}, b""),
        ("GET", "/nope", {}, b""),
        _post("/nope", k1, complaint),
    ]


def _shape(value: Any) -> Any:
    """Ids and timestamps reduced to their shape; everything else stays."""
    if isinstance(value, dict):
        return {k: _shape(v) for k, v in value.items() if k != "created_at"} | {
            k: "ts" for k in value if k == "created_at"
        }
    if isinstance(value, list):
        return [_shape(v) for v in value]
    if isinstance(value, str) and value[:3] in {"bk_", "cp_"} and len(value) == ID_LENGTH:
        return value[:3] + "..."
    return value


def _summary(response: httpx.Response) -> tuple[int, str | None, Any]:
    return (
        response.status_code,
        response.headers.get("Idempotent-Replayed"),
        _shape(response.json()),
    )


def test_fake_crm_answers_like_the_real_mock(real_mock: str) -> None:
    fake = FakeCrm()
    with (
        httpx.Client(base_url=real_mock, timeout=5.0) as real,
        httpx.Client(base_url="http://crm.test", transport=fake.transport()) as fake_client,
    ):
        for method, path, headers, body in _sequence():
            expected = real.request(method, path, headers=headers, content=body or None)
            actual = fake_client.request(method, path, headers=headers, content=body or None)

            assert _summary(actual) == _summary(expected), (method, path, body)
