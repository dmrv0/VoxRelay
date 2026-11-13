"""Task 3.2 (builder's additions): `build_registry` refuses names the `transcripts` table refuses.

A bad `STT_MODEL` must stop the worker before any connection is opened and before a single
recording is sent to a provider: the table's CHECK would otherwise reject the row only after the
(real, quota-spending) call had been made and its transcript lost.
"""

import base64
import re

import pytest
from pydantic import SecretStr

from tests.support import REPO_ROOT
from voxrelay.config import ConfigError, Settings
from voxrelay.queue.model import Step
from voxrelay.steps import build_registry, build_stt, validate_stt_names
from voxrelay.stt.model import MODEL_RE, PROVIDER_RE, SttRequest, Transcript

KEY = SecretStr(base64.b64encode(bytes(range(32))).decode())
LONG_NAME = "m" * 129


def _check_pattern(column: str) -> str:
    """The regex of `transcripts.<column>`'s CHECK, as written in the table's migration."""
    (path,) = REPO_ROOT.glob("migrations/*transcripts*.sql")
    found = re.search(rf"{column} text NOT NULL CHECK \({column} ~ '([^']+)'\)", path.read_text())
    assert found is not None, column
    return found.group(1)


def test_name_patterns_are_the_tables_check_patterns() -> None:
    assert PROVIDER_RE.pattern == _check_pattern("provider").replace("$", r"\Z")
    assert MODEL_RE.pattern == _check_pattern("model").replace("$", r"\Z")


@pytest.mark.parametrize(
    "model",
    ["whisper large", "whisper-large-v3\n", "", LONG_NAME, "whïsper"],
)
def test_groq_model_the_table_would_refuse_is_a_config_error(
    clean_settings_env: pytest.MonkeyPatch, model: str
) -> None:
    settings = Settings(stt_provider="groq", stt_model=model, transcript_key=KEY)

    with pytest.raises(ConfigError) as excinfo:
        build_registry(settings)

    assert str(excinfo.value) == "STT_MODEL is not an allowed model name"  # never the value


@pytest.mark.parametrize("model", ["whisper-large-v3", "whisper-large-v3-turbo", "a" * 128])
def test_groq_model_names_the_table_accepts_register(
    clean_settings_env: pytest.MonkeyPatch, model: str
) -> None:
    settings = Settings(stt_provider="groq", stt_model=model, transcript_key=KEY)

    assert set(build_registry(settings)) == {
        Step.TRANSCRIBE,
        Step.MASK,
        Step.EXTRACT,
        Step.CRM_SYNC,
    }


@pytest.mark.parametrize("size", ["../x", "Small Model", "small\n", "a/b"])
def test_local_size_the_table_would_refuse_is_a_config_error(
    clean_settings_env: pytest.MonkeyPatch, size: str
) -> None:
    settings = Settings(stt_provider="local", local_whisper_model=size, transcript_key=KEY)

    with pytest.raises(ConfigError) as excinfo:
        build_registry(settings)

    assert str(excinfo.value) == "LOCAL_WHISPER_MODEL is not an allowed model size"


def test_a_bad_model_fails_before_a_provider_exists(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    settings = Settings(stt_provider="groq", stt_model="bad model")

    with pytest.raises(ConfigError):
        build_stt(settings)  # no TRANSCRIPT_KEY needed to see it: the provider is the first check


class _Named:
    """A provider that is nothing but its two names (never called)."""

    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model

    def transcribe(self, request: SttRequest) -> Transcript:
        raise AssertionError("names are validated without a call")


@pytest.mark.parametrize("provider", ["Groq", "", "g" * 33, "gr oq", "groq\n"])
def test_a_provider_name_the_table_would_refuse_is_a_config_error(provider: str) -> None:
    with pytest.raises(ConfigError) as excinfo:
        validate_stt_names(_Named(provider, "whisper-large-v3"))

    assert str(excinfo.value) == "STT_PROVIDER is not an allowed provider name"


def test_names_the_table_accepts_pass() -> None:
    validate_stt_names(_Named("groq", "whisper-large-v3"))
    validate_stt_names(_Named("local", "faster-whisper/large-v3"))
