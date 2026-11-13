"""Task 2.4: the freeze helper of the kill tests retries a bounded number of times (no database)."""

import signal
from unittest.mock import MagicMock

import pytest

from tests.integration import pg_activity
from tests.integration.pg_activity import freeze_outside_a_transaction

STOP, CONT = signal.SIGSTOP, signal.SIGCONT


class _Child:
    def __init__(self) -> None:
        self.sent: list[signal.Signals] = []

    def send(self, signum: signal.Signals) -> None:
        self.sent.append(signum)


def _counts(monkeypatch: pytest.MonkeyPatch, *values: int) -> None:
    remaining = iter(values)
    monkeypatch.setattr(pg_activity, "idle_in_transaction_count", lambda admin, db: next(remaining))


def test_freeze_stops_once_when_no_backend_is_in_a_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _counts(monkeypatch, 0)
    child = _Child()

    freeze_outside_a_transaction(child, MagicMock(), "db", pause_s=0)

    assert child.sent == [STOP]


def test_freeze_resumes_and_retries_while_a_transaction_is_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _counts(monkeypatch, 1, 2, 0)
    child = _Child()

    freeze_outside_a_transaction(child, MagicMock(), "db", pause_s=0)

    assert child.sent == [STOP, CONT, STOP, CONT, STOP]


def test_freeze_gives_up_after_the_bounded_tries_leaving_the_child_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _counts(monkeypatch, 1, 1, 1)
    child = _Child()

    with pytest.raises(AssertionError, match="3 tries"):
        freeze_outside_a_transaction(child, MagicMock(), "db", tries=3, pause_s=0)

    assert child.sent == [STOP, CONT] * 3
