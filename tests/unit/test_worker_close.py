"""Task 3.2 (builder's additions): the worker closes what its step handlers hold when it ends."""

import base64
import threading
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from voxrelay import cli
from voxrelay.config import Settings
from voxrelay.crypto import TranscriptCipher
from voxrelay.queue.model import Step
from voxrelay.queue.worker import WorkerConfig
from voxrelay.steps import build_registry, close_registry
from voxrelay.steps.base import Registry, StepContext, StepResult
from voxrelay.steps.transcribe import TranscribeStep
from voxrelay.stt.fake import FakeSTT
from voxrelay.stt.groq import GroqSTT
from voxrelay.stt.model import SttRequest, Transcript

KEY = SecretStr(base64.b64encode(bytes(range(32))).decode())
CIPHER = TranscriptCipher("k1", bytes(range(32)))


class _Closable:
    """A provider that counts how often it was closed."""

    provider = "fake"
    model = "m"

    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1

    def transcribe(self, request: SttRequest) -> Transcript:
        raise AssertionError("never transcribes")


def _registry(stt: Any) -> Registry:
    return {Step.TRANSCRIBE: TranscribeStep(stt, CIPHER, Path("/x"))}


def _other_step(ctx: StepContext) -> StepResult:
    return StepResult()


def test_close_registry_closes_the_provider_once() -> None:
    stt = _Closable()

    close_registry(_registry(stt))

    assert stt.closed == 1


def test_close_registry_skips_a_provider_without_close() -> None:
    close_registry(_registry(FakeSTT()))  # no `close`: nothing to do, no error


def test_close_registry_skips_other_handlers() -> None:
    close_registry({Step.MASK: _other_step})


def test_close_registry_closes_a_real_groq_client(clean_settings_env: pytest.MonkeyPatch) -> None:
    registry = build_registry(Settings(stt_provider="groq", transcript_key=KEY))
    handler = registry[Step.TRANSCRIBE]
    assert isinstance(handler, TranscribeStep)
    assert isinstance(handler.stt, GroqSTT)

    close_registry(registry)

    assert handler.stt._client.is_closed  # the pool must be released


def _patched_worker(
    monkeypatch: pytest.MonkeyPatch, stt: _Closable, outcome: Exception | None
) -> None:
    monkeypatch.setattr(cli, "build_registry", lambda settings, audio_base_dir: _registry(stt))
    monkeypatch.setattr(cli, "install_stop_signals", lambda stop: None)

    def run(connect: Any, registry: Registry, config: WorkerConfig, stop: threading.Event) -> int:
        assert stt.closed == 0  # still open while the worker runs
        if outcome is not None:
            raise outcome
        return 0

    monkeypatch.setattr(cli, "run_worker", run)


def test_the_cli_closes_the_provider_after_the_worker_stops(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    stt = _Closable()
    _patched_worker(clean_settings_env, stt, None)
    clean_settings_env.setenv("APP_DB_PASSWORD", "x")

    assert cli.main(["worker"]) == 0

    assert stt.closed == 1


def test_the_cli_closes_the_provider_when_the_worker_crashes(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    stt = _Closable()
    _patched_worker(clean_settings_env, stt, RuntimeError("queue write failed"))
    clean_settings_env.setenv("APP_DB_PASSWORD", "x")

    assert cli.main(["worker"]) == 1

    assert stt.closed == 1
