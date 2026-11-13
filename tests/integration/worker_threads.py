"""Task 2.3: run `run_worker` in threads and poll the database until a condition holds.

Used by the worker, reprocess and kill tests ("run until X" = poll until X within a deadline,
then ask the workers to stop and wait for them). Worker threads open their own connections.
"""

import dataclasses
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from tests.integration.queue_fixtures import wait_until
from tests.integration.sqlutil import Conn
from voxrelay.queue.worker import WorkerConfig, run_worker
from voxrelay.steps.base import Registry

DEADLINE_S = 15.0
STOP_WAIT_S = 15.0


def _zero() -> float:
    return 0.0


class WorkerPool:
    """`count` worker threads started on `registry`; `stop_and_join` returns the steps they ran."""

    def __init__(
        self, connect: Callable[[], Conn], registry: Registry, config: WorkerConfig, count: int
    ) -> None:
        self.stop = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=count)
        self.futures: list[Future[int]] = [
            self._pool.submit(
                run_worker,
                connect,
                registry,
                dataclasses.replace(config, worker_id=f"{config.worker_id}-{index}")
                if count > 1
                else config,
                self.stop,
                rand=_zero,
            )
            for index in range(count)
        ]

    def check_alive(self) -> None:
        """Surface the error of a worker thread that already ended (a crash must fail the test)."""
        for future in self.futures:
            if future.done():
                future.result()

    def stop_and_join(self) -> int:
        self.stop.set()
        try:
            return sum(future.result(timeout=STOP_WAIT_S) for future in self.futures)
        finally:
            self._pool.shutdown(wait=False, cancel_futures=True)


def run_until(  # noqa: PLR0913 - the pool's inputs plus what to wait for
    connect: Callable[[], Conn],
    registry: Registry,
    config: WorkerConfig,
    condition: Callable[[], bool],
    *,
    what: str,
    workers: int = 1,
    timeout_s: float = DEADLINE_S,
) -> int:
    """Run `workers` workers until `condition()` is true (polled), stop them, return steps run."""
    pool = WorkerPool(connect, registry, config, workers)

    def reached() -> bool:
        pool.check_alive()
        return condition()

    try:
        wait_until(reached, timeout_s=timeout_s, what=what)
    finally:
        steps_run = pool.stop_and_join()
    return steps_run
