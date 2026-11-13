"""Task 6.3: N `run_worker` threads on one database, until no job is waiting or running.

Each thread is a worker in miniature: its own connections, its own `worker_id`, its own registry
(so its own `CrmClient` and HTTP pool) built the way production builds it, and the shared Postgres
rate limiter. Threads rather than processes or compose replicas: the kill proofs live in Task 2.4.
`run_workers` fails the test with the `render_status` table when the queue does not drain in time,
and with the exception type when a worker dies on a database error.
"""

import threading
import time
from collections.abc import Callable
from contextlib import suppress
from typing import Final

import psycopg

from tests.integration.sqlutil import Conn, scalar
from voxrelay.config import Settings
from voxrelay.queue.errors import RetryPolicy
from voxrelay.queue.jobs import job_status
from voxrelay.queue.render import render_status
from voxrelay.queue.worker import WorkerConfig, run_worker
from voxrelay.steps.base import Registry

WORKERS: Final = 4
LEASE_SECONDS: Final = 30
POLL_S: Final = 0.2
DRAIN_TIMEOUT_S: Final = 300.0
CHAOS_POLICY: Final = RetryPolicy(base_s=0.2, cap_s=2.0)
JOIN_TIMEOUT_S: Final = 60.0
CHECK_PAUSE_S: Final = 0.5
CONNECT_TIMEOUT_S: Final = 15

# Builds one worker's registry from its connection factory; the second item closes what it holds.
RegistryBuilder = Callable[[Callable[[], Conn]], tuple[Registry, Callable[[], None]]]

_ACTIVE: Final = "SELECT count(*) FROM jobs WHERE state IN ('queued', 'retry_wait', 'running')"


def crm_registry_builder(base_url: str) -> RegistryBuilder:
    """Registry with the real `CrmSyncStep` over a real client and the shared Postgres limiter."""

    def build(connect: Callable[[], Conn]) -> tuple[Registry, Callable[[], None]]:
        from voxrelay.crm.client import CrmClient  # noqa: PLC0415 - Task 6.2's modules
        from voxrelay.crm.limiter import PostgresRateLimiter, crm_resource  # noqa: PLC0415
        from voxrelay.queue.model import Step  # noqa: PLC0415
        from voxrelay.steps.crm_sync import CrmSyncStep  # noqa: PLC0415

        client = CrmClient(base_url, PostgresRateLimiter(connect, crm_resource(base_url)))
        return {Step.CRM_SYNC: CrmSyncStep(client)}, client.close

    return build


def active_jobs(admin: Conn) -> int:
    return int(scalar(admin, _ACTIVE))


def _worker(
    connect: Callable[[], Conn],
    build: RegistryBuilder,
    config: WorkerConfig,
    stop: threading.Event,
    errors: list[str],
) -> None:
    close: Callable[[], None] | None = None
    try:
        registry, close = build(connect)
        run_worker(connect, registry, config, stop)
    except Exception as exc:  # reported by the test thread; the type name only
        errors.append(f"{config.worker_id}: {type(exc).__name__}")
    finally:
        if close is not None:
            close()


def _table(connect: Callable[[], Conn], tenant: str) -> str:
    with connect() as conn:
        return render_status(job_status(conn, tenant))


def run_workers(  # noqa: PLR0913 - the harness knobs, all keyword-only with defaults
    settings: Settings,
    database: str,
    admin: Conn,
    build: RegistryBuilder,
    *,
    workers: int = WORKERS,
    timeout_s: float = DRAIN_TIMEOUT_S,
    policy: RetryPolicy = CHAOS_POLICY,
    tenant: str = "demo",
) -> None:
    """Run `workers` threads until no job is queued, waiting or running; `AssertionError` if not."""
    opened: list[Conn] = []
    lock = threading.Lock()

    def connect() -> Conn:
        conn = psycopg.connect(
            settings.app_dsn(database), autocommit=True, connect_timeout=CONNECT_TIMEOUT_S
        )
        with lock:
            opened.append(conn)
        return conn

    stop = threading.Event()
    errors: list[str] = []
    threads = [
        threading.Thread(
            target=_worker,
            args=(
                connect,
                build,
                WorkerConfig(
                    f"w-chaos-{index}",
                    lease_seconds=LEASE_SECONDS,
                    poll_seconds=POLL_S,
                    policy=policy,
                ),
                stop,
                errors,
            ),
            daemon=True,
        )
        for index in range(1, workers + 1)
    ]
    for thread in threads:
        thread.start()
    drained = _await_drain(admin, errors, timeout_s)
    table = "" if drained else _table(connect, tenant)
    stop.set()
    for thread in threads:
        thread.join(JOIN_TIMEOUT_S)
    with lock:
        for conn in opened:
            with suppress(psycopg.Error):
                conn.close()
    assert not errors, f"workers crashed: {errors}"
    assert drained, f"queue did not drain in {timeout_s} s:\n{table}"


def _await_drain(admin: Conn, errors: list[str], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if errors or active_jobs(admin) == 0:
            return not errors
        time.sleep(CHECK_PAUSE_S)
    return False
