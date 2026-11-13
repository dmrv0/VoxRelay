"""Task 2.3: spawn a real child process (worker) with a stderr file, signals and deadlines.

Rules every subprocess test follows (docs/tasks/24-kill-and-resume-tests.md):
- stderr goes to a file, never a pipe (a full pipe would block the child, a reader would block us);
- every wait is a poll with a deadline, so a hang fails the test instead of blocking the suite;
- the child is killed in a `finally`, so a failing assertion never leaves a process behind.
"""

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tests.support import REPO_ROOT

POLL_S = 0.05
KILL_WAIT_S = 10.0


class ChildProcess:
    """A running child: read its JSON log events, signal it, wait for it with a deadline."""

    def __init__(self, process: subprocess.Popen[bytes], stderr_path: Path) -> None:
        self._process = process
        self._stderr_path = stderr_path

    @property
    def returncode(self) -> int | None:
        return self._process.poll()

    def stderr_text(self) -> str:
        return self._stderr_path.read_text(encoding="utf-8", errors="replace")

    def events(self) -> list[dict[str, Any]]:
        """Every JSON log line the child wrote to stderr so far."""
        found: list[dict[str, Any]] = []
        for line in self.stderr_text().splitlines():
            if line.startswith("{"):
                try:
                    found.append(json.loads(line))
                except json.JSONDecodeError:  # a line still being written
                    continue
        return found

    def count_event(self, event: str) -> int:
        return sum(1 for entry in self.events() if entry.get("event") == event)

    def wait_for_event(self, event: str, timeout_s: float) -> None:
        """Poll stderr until the child logged `event`; fail (with the stderr) on the deadline."""
        deadline = time.monotonic() + timeout_s
        while self.count_event(event) == 0:
            if self.returncode is not None:
                raise AssertionError(f"child exited ({self.returncode}) before {event!r}")
            if time.monotonic() > deadline:
                raise AssertionError(f"no {event!r} within {timeout_s} s: {self.stderr_text()!r}")
            time.sleep(POLL_S)

    def send(self, signum: signal.Signals) -> None:
        self._process.send_signal(signum)

    def wait_exit(self, timeout_s: float) -> int:
        """The exit code; fail if the child is still running after `timeout_s` seconds."""
        try:
            return self._process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise AssertionError(f"child still running after {timeout_s} s") from None

    def kill(self) -> None:
        """SIGKILL (works on a stopped child too) and reap; safe to call twice."""
        if self._process.poll() is None:
            self._process.kill()
        self._process.wait(timeout=KILL_WAIT_S)


@contextmanager
def spawn(  # noqa: PLR0913 - one keyword per child setting
    module: str,
    args: Sequence[str],
    *,
    database: str,
    tmp_path: Path,
    name: str = "child",
    env: Mapping[str, str] | None = None,
) -> Iterator[ChildProcess]:
    """Run `python -m module args` from the repo root against `database`; kill it on exit.

    `env` adds or overrides environment variables of the child (Task 3.1: provider, key).
    """
    stderr_path = tmp_path / f"{name}.stderr"
    child_env = {**os.environ, **(env or {}), "POSTGRES_DB": database}
    with stderr_path.open("wb") as stderr:
        process = subprocess.Popen(  # noqa: S603 - fixed argv built by the test, no shell
            [sys.executable, "-m", module, *args],
            cwd=REPO_ROOT,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr,
        )
        child = ChildProcess(process, stderr_path)
        try:
            yield child
        finally:
            child.kill()


def worker_args(  # noqa: PLR0913 - one keyword per worker_proc flag
    worker_id: str,
    *,
    lease_seconds: int,
    heartbeat_seconds: float,
    poll_seconds: float,
    sleeps: Sequence[str] = (),
    exit_after: int | None = None,
) -> list[str]:
    """Flags for `tests.integration.worker_proc` (`sleeps` items look like `transcribe=60`)."""
    args = [
        "--worker-id",
        worker_id,
        "--lease-seconds",
        str(lease_seconds),
        "--heartbeat-seconds",
        str(heartbeat_seconds),
        "--poll-seconds",
        str(poll_seconds),
    ]
    for item in sleeps:
        args += ["--sleep", item]
    if exit_after is not None:
        args += ["--exit-after", str(exit_after)]
    return args
