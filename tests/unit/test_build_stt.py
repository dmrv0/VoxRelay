"""Task 3.2: `build_stt` / `build_registry` once Groq and local providers exist."""

import base64
from uuid import UUID

import pytest
from pydantic import SecretStr

from tests.fakes.wav import wav_bytes
from voxrelay.config import Settings
from voxrelay.queue.errors import PermanentError
from voxrelay.queue.model import Step
from voxrelay.steps import build_registry, build_stt
from voxrelay.steps.transcribe import TranscribeStep
from voxrelay.stt.fake import FakeSTT
from voxrelay.stt.groq import GroqSTT
from voxrelay.stt.local import LocalSTT
from voxrelay.stt.model import SttRequest

KEY = SecretStr(base64.b64encode(bytes(range(32))).decode())


def test_build_stt_per_provider(clean_settings_env: pytest.MonkeyPatch) -> None:
    groq = build_stt(Settings(stt_provider="groq", stt_model="whisper-large-v3-turbo"))
    local = build_stt(Settings(stt_provider="local", local_whisper_model="medium"))
    fake = build_stt(Settings(stt_provider="fake"))

    assert isinstance(groq, GroqSTT)
    assert (groq.provider, groq.model) == ("groq", "whisper-large-v3-turbo")
    assert isinstance(local, LocalSTT)
    assert (local.provider, local.model) == ("local", "faster-whisper/medium")
    assert isinstance(fake, FakeSTT)


def test_default_groq_model_is_whisper_large_v3(clean_settings_env: pytest.MonkeyPatch) -> None:
    stt = build_stt(Settings(stt_provider="groq"))

    assert stt is not None
    assert stt.model == "whisper-large-v3"


def test_groq_without_key_still_registers_and_fails_each_job_as_auth(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    settings = Settings(stt_provider="groq", transcript_key=KEY)

    registry = build_registry(settings)
    handler = registry[Step.TRANSCRIBE]

    assert set(registry) == {Step.TRANSCRIBE, Step.MASK, Step.EXTRACT, Step.CRM_SYNC}
    assert isinstance(handler, TranscribeStep)
    request = SttRequest(UUID(int=1), wav_bytes(seconds=0.1), 0.1, "tr")
    with pytest.raises(PermanentError) as excinfo:
        handler.stt.transcribe(request)
    assert excinfo.value.error.code == "auth"


def test_local_provider_registers_without_the_package(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    registry = build_registry(Settings(stt_provider="local", transcript_key=KEY))

    assert set(registry) == {Step.TRANSCRIBE, Step.MASK, Step.EXTRACT, Step.CRM_SYNC}
