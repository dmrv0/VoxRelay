"""Task 6.3: the real `crm-mock/server.py` as a subprocess, plus a recording HTTP transport.

`start_real_crm` runs the unmodified mock with its own free port and its own temp state file, so
no test shares state with another or with the compose `crm-mock` service. `RecordingTransport`
wraps the real HTTP transport of a `CrmClient`: it sees every request the client sends and whether
the mock answered it as a replay (`Idempotent-Replayed: true`), which the mock does not expose in
any other way. Everything here is fictional; the mock logs go to DEVNULL.

`voxrelay.crm.*` and `voxrelay.steps.crm_sync` are imported lazily (they are Task 6.2's), so the
fixture self-checks run without them.
"""

import itertools
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx
import pytest

from tests.fakes.crm import NoopLimiter, no_sleep, zero_rand
from tests.integration.sqlutil import Conn
from tests.support import REPO_ROOT

if TYPE_CHECKING:
    from voxrelay.crm.client import CrmClient

SERVER_PATH: Final = REPO_ROOT / "crm-mock" / "server.py"
CHAOS_SEED: Final = "6303"
HEALTH_TRIES: Final = 100
HEALTH_PAUSE_S: Final = 0.1
STOP_WAIT_S: Final = 5.0
HTTP_TIMEOUT_S: Final = 10.0
Json = dict[str, Any]


@dataclass(frozen=True)
class RealCrm:
    """A running mock: where it listens and where it keeps its state."""

    base_url: str
    state_file: Path
    chaos: bool
    process: "subprocess.Popen[bytes]" = field(repr=False, compare=False)

    def records(self) -> tuple[list[Json], list[Json]]:
        return crm_records(self.base_url)

    def booking_calls(self) -> list[str]:
        return [str(b["call_id"]) for b in self.records()[0]]


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def crm_records(base_url: str) -> tuple[list[Json], list[Json]]:
    """`(bookings, complaints)` from `GET /bookings` and `GET /complaints` (never chaotic)."""
    bookings = httpx.get(f"{base_url}/bookings", timeout=HTTP_TIMEOUT_S).json()["bookings"]
    complaints = httpx.get(f"{base_url}/complaints", timeout=HTTP_TIMEOUT_S).json()["complaints"]
    return list(bookings), list(complaints)


def health_chaos(base_url: str) -> bool:
    """The `chaos` flag the mock reports on `GET /health` (never chaotic itself)."""
    reply = httpx.get(f"{base_url}/health", timeout=HTTP_TIMEOUT_S).json()
    return bool(reply["chaos"])


def _wait_healthy(process: "subprocess.Popen[bytes]", base_url: str) -> None:
    for _ in range(HEALTH_TRIES):
        if process.poll() is not None:
            raise AssertionError(f"crm-mock exited early with code {process.returncode}")
        try:
            if httpx.get(f"{base_url}/health", timeout=1.0).status_code == httpx.codes.OK:
                return
        except httpx.TransportError:
            time.sleep(HEALTH_PAUSE_S)
    raise AssertionError("crm-mock did not answer /health in time")


def _stop(process: "subprocess.Popen[bytes]") -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(STOP_WAIT_S)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def start_real_crm(state_dir: Path, *, chaos: bool) -> Iterator[RealCrm]:
    """Run `crm-mock/server.py` (own port, `CHAOS_SEED`, state in `state_dir`) for the block."""
    assert SERVER_PATH.is_file(), "crm-mock/server.py is not mounted (docker compose tests mount)"
    state_dir.mkdir(parents=True, exist_ok=True)
    port = _free_port()
    state_file = state_dir / "state.json"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PORT": str(port),
        "CHAOS": "1" if chaos else "0",
        "CHAOS_SEED": CHAOS_SEED,
        "STATE_FILE": str(state_file),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    process = subprocess.Popen(  # noqa: S603 - fixed argv: this interpreter and the mock script
        [sys.executable, str(SERVER_PATH)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        _wait_healthy(process, base_url)
        assert health_chaos(base_url) is chaos, "crm-mock does not run with the requested CHAOS"
        yield RealCrm(base_url, state_file, chaos, process)
    finally:
        _stop(process)


@pytest.fixture
def real_crm(tmp_path: Path) -> Iterator[Callable[[bool], RealCrm]]:
    """Factory `real_crm(chaos)`: a fresh mock per call, all stopped at teardown."""
    with ExitStack() as stack:
        started = itertools.count()

        def start(chaos: bool = False) -> RealCrm:
            state_dir = tmp_path / f"crm{next(started)}"
            return stack.enter_context(start_real_crm(state_dir, chaos=chaos))

        yield start


@dataclass(frozen=True)
class Call:
    """One request the client sent and how the mock answered it."""

    method: str
    path: str
    status: int
    replayed: bool


class RecordingTransport(httpx.BaseTransport):
    """The real HTTP transport that notes every request/response pair (thread safe)."""

    def __init__(self) -> None:
        self._inner = httpx.HTTPTransport()
        self._lock = threading.Lock()
        self._calls: list[Call] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self._inner.handle_request(request)
        replayed = response.headers.get("Idempotent-Replayed") == "true"
        call = Call(request.method, request.url.path, response.status_code, replayed)
        with self._lock:
            self._calls.append(call)
        return response

    def close(self) -> None:
        self._inner.close()

    @property
    def calls(self) -> list[Call]:
        with self._lock:
            return list(self._calls)

    def posts(self, path: str | None = None) -> list[Call]:
        return [c for c in self.calls if c.method == "POST" and path in (None, c.path)]

    def count(self, method: str, path: str) -> int:
        return sum(1 for c in self.calls if (c.method, c.path) == (method, path))


def real_client(crm: RealCrm, transport: httpx.BaseTransport | None = None) -> "CrmClient":
    """A real `CrmClient` over real HTTP to `crm`: no limiter wait, no retry sleep, no jitter."""
    from voxrelay.crm.client import CrmClient  # noqa: PLC0415 - Task 6.2's module

    return CrmClient(
        crm.base_url,
        NoopLimiter(),
        transport=transport,
        max_sends=3,
        sleep=no_sleep,
        rand=zero_rand,
    )


@contextmanager
def real_step(crm: RealCrm) -> Iterator[tuple[Any, RecordingTransport]]:
    """The real `CrmSyncStep` on a real client over a `RecordingTransport` to `crm`."""
    from voxrelay.steps.crm_sync import CrmSyncStep  # noqa: PLC0415 - Task 6.2's module

    transport = RecordingTransport()
    client = real_client(crm, transport)
    try:
        yield CrmSyncStep(client), transport
    finally:
        client.close()


def reset_database(admin: Conn) -> None:
    """What `clean_db` does (tenant tables emptied, extra tenants removed), for module scope."""
    from psycopg import sql  # noqa: PLC0415 - only this helper needs it

    from tests.integration.conftest import SEED_TENANTS  # noqa: PLC0415
    from tests.integration.meta import tenant_tables  # noqa: PLC0415

    tables = tenant_tables(admin)
    if tables:
        names = sql.SQL(", ").join(sql.Identifier(table) for table in tables)
        admin.execute(sql.SQL("TRUNCATE {} RESTART IDENTITY CASCADE").format(names))
    admin.execute("DELETE FROM tenants WHERE id <> ALL(%s)", (list(SEED_TENANTS),))
