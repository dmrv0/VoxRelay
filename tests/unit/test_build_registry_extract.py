"""Task 5.1: `build_intent_extractor` / `build_registry` once the extract step exists."""

import base64

import pytest
from pydantic import SecretStr

from voxrelay.config import ConfigError, Settings
from voxrelay.llm.extract_model import CallExtraction, ExtractRequest, IntentExtractor
from voxrelay.llm.fake_extract import FakeIntentExtractor
from voxrelay.llm.groq import GroqIntentExtractor
from voxrelay.queue.model import Step
from voxrelay.steps import build_intent_extractor, build_registry, close_registry
from voxrelay.steps.extract import ExtractStep

KEY = SecretStr(base64.b64encode(bytes(range(32))).decode())


class _Closable:
    """An extractor that counts `close` calls."""

    provider = "fake"
    model = "fake-extract-1"

    def __init__(self) -> None:
        self.closed = 0

    def extract(self, request: ExtractRequest) -> CallExtraction:
        return CallExtraction.empty()

    def close(self) -> None:
        self.closed += 1


def test_registry_has_extract(clean_settings_env: pytest.MonkeyPatch) -> None:
    settings = Settings(stt_provider="fake", llm_provider="fake", transcript_key=KEY)

    registry = build_registry(settings)
    handler = registry[Step.EXTRACT]

    assert set(registry) == {Step.TRANSCRIBE, Step.MASK, Step.EXTRACT, Step.CRM_SYNC}
    assert isinstance(handler, ExtractStep)
    assert isinstance(handler.extractor, FakeIntentExtractor)
    assert isinstance(build_intent_extractor(Settings(llm_provider="fake")), FakeIntentExtractor)


def test_groq_extractor_defaults(clean_settings_env: pytest.MonkeyPatch) -> None:
    default = build_intent_extractor(Settings(llm_provider="groq"))
    custom = build_intent_extractor(Settings(llm_provider="groq", llm_model="openai/gpt-oss-20b"))

    assert isinstance(default, GroqIntentExtractor)
    assert (default.provider, default.model) == ("groq", "openai/gpt-oss-120b")
    assert isinstance(custom, GroqIntentExtractor)
    assert custom.model == "openai/gpt-oss-20b"  # builds without a key: no request is made
    registry = build_registry(
        Settings(stt_provider="fake", llm_provider="groq", transcript_key=KEY)
    )
    handler = registry[Step.EXTRACT]
    assert isinstance(handler, ExtractStep)
    assert isinstance(handler.extractor, GroqIntentExtractor)


@pytest.mark.parametrize("model", ["bad model", "", "a" * 129, "x\n"])
def test_bad_llm_model_is_config_error(clean_settings_env: pytest.MonkeyPatch, model: str) -> None:
    settings = Settings(llm_provider="groq", llm_model=model)

    with pytest.raises(ConfigError) as excinfo:
        build_intent_extractor(settings)

    assert str(excinfo.value) == "LLM_MODEL is not an allowed model name"
    assert "bad model" not in str(excinfo.value)
    with pytest.raises(ConfigError, match="LLM_MODEL"):
        build_registry(
            Settings(stt_provider="fake", llm_provider="groq", llm_model=model, transcript_key=KEY)
        )


def test_close_registry_closes_extractor() -> None:
    spy = _Closable()
    extractor: IntentExtractor = spy

    close_registry({Step.EXTRACT: ExtractStep(extractor)})
    close_registry({Step.EXTRACT: ExtractStep(FakeIntentExtractor())})  # no `close`: skipped

    assert spy.closed == 1
