"""Task 2.3: WorkerConfig validation, default worker id, stop signals (pure, no database)."""

import dataclasses
import os
import platform
import signal
import socket
import threading
from collections.abc import Iterator

import pytest

from voxrelay.queue.claim import WORKER_ID_RE
from voxrelay.queue.errors import RetryPolicy
from voxrelay.queue.worker import (
    DEFAULT_POLL_SECONDS,
    WorkerConfig,
    default_worker_id,
    install_stop_signals,
)

MAX_ID = 128


@pytest.fixture
def restored_signals() -> Iterator[None]:
    term, interrupt = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGTERM, term)
    signal.signal(signal.SIGINT, interrupt)


def test_defaults() -> None:
    config = WorkerConfig("w-1")

    assert (config.lease_seconds, config.heartbeat_seconds) == (30, 10.0)
    assert (config.poll_seconds, DEFAULT_POLL_SECONDS) == (1.0, 1.0)
    assert config.policy == RetryPolicy()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.lease_seconds = 5  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"worker_id": ""},
        {"worker_id": "w 1"},
        {"worker_id": "a" * (MAX_ID + 1)},
        {"lease_seconds": 0},
        {"lease_seconds": 3601},
        {"heartbeat_seconds": 0.0},
        {"heartbeat_seconds": 30.0},
        {"heartbeat_seconds": 31.0},
        {"poll_seconds": 0.0},
    ],
)
def test_invalid_config_is_rejected(kwargs: dict[str, object]) -> None:
    params: dict[str, object] = {"worker_id": "w-1", **kwargs}
    with pytest.raises(ValueError):
        WorkerConfig(**params)  # type: ignore[arg-type]


def test_default_worker_id_is_always_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    for hostname in ("host name/ä", "h" * 300):
        monkeypatch.setattr(socket, "gethostname", lambda name=hostname: name)
        monkeypatch.setattr(platform, "node", lambda name=hostname: name)

        worker_id = default_worker_id()

        assert WORKER_ID_RE.match(worker_id), worker_id
        assert len(worker_id) <= MAX_ID
    monkeypatch.setattr(socket, "gethostname", lambda: "plain-host")
    monkeypatch.setattr(platform, "node", lambda: "plain-host")
    assert default_worker_id().endswith(f"-{os.getpid()}")


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_install_stop_signals_sets_the_event(
    restored_signals: None, signum: signal.Signals
) -> None:
    stop = threading.Event()
    install_stop_signals(stop)

    signal.raise_signal(signum)

    assert stop.wait(2.0)
