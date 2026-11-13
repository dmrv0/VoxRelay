"""Task 4.2: `build_name_detector` / `build_registry` once the mask step exists."""

import base64
from pathlib import Path

import pytest
from pydantic import SecretStr

from voxrelay.config import ConfigError, Settings
from voxrelay.crypto import TranscriptCipher
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.llm.groq import GroqNameDetector
from voxrelay.llm.model import NameDetector, NameRequest
from voxrelay.queue.model import Step
from voxrelay.steps import build_name_detector, build_registry, close_registry
from voxrelay.steps.mask import MaskStep

KEY = SecretStr(base64.b64encode(bytes(range(32))).decode())


class _Closable:
    """A name detector that counts `close` calls."""

    provider = "fake"
    model = "fake-names-1"

    def __init__(self) -> None:
        self.closed = 0

    def detect_names(self, request: NameRequest) -> tuple[str, ...]:
        return ()

    def close(self) -> None:
        self.closed += 1


def test_registry_has_transcribe_mask_and_extract(clean_settings_env: pytest.MonkeyPatch) -> None:
    settings = Settings(stt_provider="fake", llm_provider="fake", transcript_key=KEY)

    registry = build_registry(settings, audio_base_dir=Path("/x"))
    handler = registry[Step.MASK]

    assert set(registry) == {Step.TRANSCRIBE, Step.MASK, Step.EXTRACT, Step.CRM_SYNC}
    assert isinstance(handler, MaskStep)
    assert isinstance(handler.names, FakeNameDetector)
    assert isinstance(handler.cipher, TranscriptCipher)


def test_groq_name_detector_defaults(clean_settings_env: pytest.MonkeyPatch) -> None:
    default = build_name_detector(Settings(llm_provider="groq"))
    custom = build_name_detector(
        Settings(llm_provider="groq", llm_name_model="openai/gpt-oss-120b")
    )

    assert isinstance(default, GroqNameDetector)
    assert (default.provider, default.model) == ("groq", "openai/gpt-oss-20b")
    assert isinstance(custom, GroqNameDetector)
    assert custom.model == "openai/gpt-oss-120b"


def test_fake_name_detector_from_settings(clean_settings_env: pytest.MonkeyPatch) -> None:
    assert isinstance(build_name_detector(Settings(llm_provider="fake")), FakeNameDetector)


def test_groq_without_key_still_builds_the_registry(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    registry = build_registry(
        Settings(stt_provider="fake", llm_provider="groq", transcript_key=KEY)
    )

    handler = registry[Step.MASK]
    assert isinstance(handler, MaskStep)
    assert isinstance(handler.names, GroqNameDetector)


@pytest.mark.parametrize("model", ["bad model", "", "a" * 129, "x\n"])
def test_bad_name_model_is_config_error(clean_settings_env: pytest.MonkeyPatch, model: str) -> None:
    settings = Settings(llm_provider="groq", llm_name_model=model)

    with pytest.raises(ConfigError) as excinfo:
        build_name_detector(settings)

    assert "LLM_NAME_MODEL" in str(excinfo.value)
    assert str(excinfo.value) == "LLM_NAME_MODEL is not an allowed model name"


def test_bad_name_model_stops_build_registry(clean_settings_env: pytest.MonkeyPatch) -> None:
    settings = Settings(
        stt_provider="fake", llm_provider="groq", llm_name_model="bad model", transcript_key=KEY
    )

    with pytest.raises(ConfigError, match="LLM_NAME_MODEL"):
        build_registry(settings)


def test_close_registry_closes_name_detector() -> None:
    spy = _Closable()
    names: NameDetector = spy
    registry = {Step.MASK: MaskStep(names, TranscriptCipher("k1", bytes(32)))}

    close_registry(registry)

    assert spy.closed == 1


def test_close_registry_skips_a_detector_without_close() -> None:
    registry = {Step.MASK: MaskStep(FakeNameDetector(), TranscriptCipher("k1", bytes(32)))}

    close_registry(registry)  # must not raise
