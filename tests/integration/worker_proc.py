"""Task 2.3 (flag `--exit-after` used by 2.4): a real worker process for signal and kill tests.

    python -m tests.integration.worker_proc --worker-id w-a --lease-seconds 3 \
        --heartbeat-seconds 0.5 --poll-seconds 0.1 --sleep transcribe=60 [--exit-after N]

It runs the scripted `FakeSteps` registry against the database named by POSTGRES_DB (as
`voxrelay_app`, like the real worker) and logs JSON to stderr. `--sleep STEP=SECONDS` (repeatable)
makes that step block, which is how a test holds a job mid-step. Without `--exit-after` it runs
`run_worker` until SIGTERM/SIGINT; with `--exit-after N` it loops `run_once` until N claimed
steps have been handled (any outcome) and then exits 0. Test-only: nothing here ships.
"""

import argparse
import sys
import threading
from collections.abc import Sequence

import psycopg
from psycopg.rows import TupleRow

from tests.fakes.steps import FakeSteps
from voxrelay.config import load_settings
from voxrelay.db.connect import connect
from voxrelay.logging import configure_logging
from voxrelay.queue.model import Step
from voxrelay.queue.worker import WorkerConfig, install_stop_signals, run_once, run_worker


def _sleep_pair(text: str) -> tuple[Step, float]:
    name, _, seconds = text.partition("=")
    return Step(name), float(seconds)


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m tests.integration.worker_proc")
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--lease-seconds", type=int, default=30)
    parser.add_argument("--heartbeat-seconds", type=float, default=10.0)
    parser.add_argument("--poll-seconds", type=float, default=1.0)
    parser.add_argument("--sleep", action="append", default=[], type=_sleep_pair)
    parser.add_argument("--exit-after", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run until signalled (or `--exit-after` steps); return the process exit code."""
    args = _parse(argv)
    settings = load_settings()
    configure_logging(settings.log_level)
    dsn = settings.app_dsn()
    steps = FakeSteps(sleep=dict(args.sleep))
    config = WorkerConfig(
        args.worker_id,
        lease_seconds=args.lease_seconds,
        heartbeat_seconds=args.heartbeat_seconds,
        poll_seconds=args.poll_seconds,
    )
    stop = threading.Event()
    install_stop_signals(stop)

    def open_connection() -> psycopg.Connection[TupleRow]:
        return connect(dsn)

    if args.exit_after is None:
        run_worker(open_connection, steps.registry(), config, stop)
        return 0
    handled = 0
    with connect(dsn) as conn:
        while handled < args.exit_after and not stop.is_set():
            if run_once(conn, open_connection, steps.registry(), config) is None:
                stop.wait(config.poll_seconds)
            else:
                handled += 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
