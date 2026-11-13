"""Task 3.1: which step handlers `build_registry` returns for the fake STT provider."""

import base64
from pathlib import Path

import pytest
from pydantic import SecretStr

from voxrelay.config import ConfigError, Settings
from voxrelay.queue.model import Step
from voxrelay.steps import build_registry
from voxrelay.steps.transcribe import TranscribeStep
from voxrelay.stt.fake import FakeSTT

KEY = SecretStr(base64.b64encode(bytes(range(32))).decode())


def test_fake_provider_registers_transcribe(clean_settings_env: pytest.MonkeyPatch) -> None:
    settings = Settings(stt_provider="fake", transcript_key=KEY)

    registry = build_registry(settings)
    handler = registry[Step.TRANSCRIBE]

    assert set(registry) == {Step.TRANSCRIBE, Step.MASK, Step.EXTRACT, Step.CRM_SYNC}
    assert isinstance(handler, TranscribeStep)
    assert isinstance(handler.stt, FakeSTT)
    assert handler.audio_base_dir == Path("/app")
    custom = build_registry(settings, audio_base_dir=Path("/x"))[Step.TRANSCRIBE]
    assert isinstance(custom, TranscribeStep)
    assert custom.audio_base_dir == Path("/x")


def test_fake_provider_needs_transcript_key(clean_settings_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(ConfigError, match="TRANSCRIPT_KEY"):
        build_registry(Settings(stt_provider="fake"))
