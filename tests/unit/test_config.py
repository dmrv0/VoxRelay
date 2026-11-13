"""Task 1.1: environment-only settings (voxrelay.config)."""

import base64
from pathlib import Path

import pytest
from psycopg.conninfo import conninfo_to_dict
from pydantic import ValidationError

from tests.support import SETTINGS_ENV_VARS
from voxrelay.config import ConfigError, Settings, load_settings

DEFAULT_POSTGRES_PORT = 5432
KEY_BYTES = 32


def _dsn_field(dsn: str, name: str) -> object:
    return conninfo_to_dict(dsn)[name]


def _b64(length: int) -> str:
    return base64.b64encode(bytes(range(length))).decode("ascii")


def test_settings_defaults_when_env_empty(clean_settings_env: pytest.MonkeyPatch) -> None:
    for name in SETTINGS_ENV_VARS:
        clean_settings_env.setenv(name, "")

    settings = load_settings()

    assert settings.stt_provider == "groq"
    assert settings.stt_model == "whisper-large-v3"
    assert settings.llm_model == "openai/gpt-oss-120b"
    assert settings.llm_name_model == "openai/gpt-oss-20b"
    assert settings.crm_base_url == "http://crm-mock:8080"
    assert settings.postgres_port == DEFAULT_POSTGRES_PORT
    assert settings.log_level == "INFO"
    assert settings.groq_api_key is None


@pytest.mark.parametrize(
    ("name", "value"),
    [("STT_PROVIDER", "elevenlabs"), ("LLM_PROVIDER", "local")],
)
def test_settings_reject_unknown_provider(
    clean_settings_env: pytest.MonkeyPatch, name: str, value: str
) -> None:
    clean_settings_env.setenv(name, value)

    with pytest.raises(ValidationError):
        load_settings()


@pytest.mark.parametrize("stt", ["groq", "local"])
def test_demo_llm_is_refused_with_a_real_stt_provider(
    clean_settings_env: pytest.MonkeyPatch, stt: str
) -> None:
    clean_settings_env.setenv("LLM_PROVIDER", "demo")
    clean_settings_env.setenv("STT_PROVIDER", stt)

    with pytest.raises(ConfigError) as excinfo:
        load_settings()

    assert "LLM_PROVIDER" in str(excinfo.value)
    assert stt not in str(excinfo.value)
    assert "demo" not in str(excinfo.value)
    with pytest.raises(ConfigError, match="LLM_PROVIDER"):
        Settings(llm_provider="demo")  # the default STT_PROVIDER (groq) is a real one


def test_demo_llm_is_allowed_with_the_fake_stt_provider(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    clean_settings_env.setenv("LLM_PROVIDER", "demo")
    clean_settings_env.setenv("STT_PROVIDER", "fake")

    assert load_settings().llm_provider == "demo"


@pytest.mark.parametrize("llm", ["groq", "fake"])
@pytest.mark.parametrize("stt", ["groq", "local", "fake"])
def test_other_provider_pairs_are_unchanged(
    clean_settings_env: pytest.MonkeyPatch, llm: str, stt: str
) -> None:
    clean_settings_env.setenv("LLM_PROVIDER", llm)
    clean_settings_env.setenv("STT_PROVIDER", stt)

    settings = load_settings()

    assert (settings.llm_provider, settings.stt_provider) == (llm, stt)


def test_settings_ignore_dotenv_file(
    clean_settings_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / ".env").write_text("STT_MODEL=x\n", encoding="utf-8")
    clean_settings_env.chdir(tmp_path)

    settings = load_settings()

    assert settings.stt_model == "whisper-large-v3"


def test_secrets_hidden_in_repr_and_errors(clean_settings_env: pytest.MonkeyPatch) -> None:
    secrets = {
        "POSTGRES_PASSWORD": "s3cr3t-value",
        "APP_DB_PASSWORD": "app-s3cr3t-value",
        "API_DB_PASSWORD": "api-s3cr3t-value",
        "GROQ_API_KEY": "gsk_synthetic_s3cr3t",
        "TRANSCRIPT_KEY": _b64(KEY_BYTES),
    }
    for name, value in secrets.items():
        clean_settings_env.setenv(name, value)

    settings = load_settings()

    rendered = [repr(settings), str(settings), settings.model_dump_json()]
    for value in secrets.values():
        assert all(value not in text for text in rendered)

    clean_settings_env.setenv("TRANSCRIPT_KEY", "notbase64!!")
    with pytest.raises(ValidationError) as excinfo:
        load_settings()
    assert "notbase64!!" not in str(excinfo.value)


def test_transcript_key_must_decode_to_32_bytes(clean_settings_env: pytest.MonkeyPatch) -> None:
    short = _b64(16)
    clean_settings_env.setenv("TRANSCRIPT_KEY", short)
    with pytest.raises(ValidationError) as excinfo:
        load_settings()
    assert short not in str(excinfo.value)

    clean_settings_env.setenv("TRANSCRIPT_KEY", _b64(KEY_BYTES))
    settings = load_settings()
    assert settings.transcript_key is not None
    assert base64.b64decode(settings.transcript_key.get_secret_value()) == bytes(range(KEY_BYTES))


def test_dsn_builders(clean_settings_env: pytest.MonkeyPatch) -> None:
    clean_settings_env.setenv("POSTGRES_DB", "demo_probe")
    clean_settings_env.setenv("POSTGRES_USER", "admin_probe")
    clean_settings_env.setenv("POSTGRES_PASSWORD", "admin-pw-synthetic")
    clean_settings_env.setenv("APP_DB_PASSWORD", "app-pw-synthetic")
    clean_settings_env.setenv("API_DB_PASSWORD", "api-pw-synthetic")
    settings = load_settings()

    app = conninfo_to_dict(settings.app_dsn())
    assert app["user"] == "voxrelay_app"
    assert app["host"] == "postgres"
    assert app["port"] == "5432"
    assert app["dbname"] == "demo_probe"

    assert conninfo_to_dict(settings.api_dsn())["user"] == "voxrelay_api"

    admin = conninfo_to_dict(settings.admin_dsn("postgres"))
    assert admin["user"] == "admin_probe"
    assert admin["dbname"] == "postgres"


def test_dsn_passwords_match_roles(clean_settings_env: pytest.MonkeyPatch) -> None:
    clean_settings_env.setenv("POSTGRES_PASSWORD", "admin-pw-synthetic")
    clean_settings_env.setenv("APP_DB_PASSWORD", "app-pw-synthetic")
    clean_settings_env.setenv("API_DB_PASSWORD", "api-pw-synthetic")
    settings = load_settings()

    assert _dsn_field(settings.admin_dsn(), "password") == "admin-pw-synthetic"
    assert _dsn_field(settings.app_dsn(), "password") == "app-pw-synthetic"
    assert _dsn_field(settings.api_dsn(), "password") == "api-pw-synthetic"


def test_dsn_survives_special_characters_in_password(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    tricky = "p w'd\\ =x\"y"
    clean_settings_env.setenv("APP_DB_PASSWORD", tricky)
    settings = load_settings()

    assert _dsn_field(settings.app_dsn(), "password") == tricky


@pytest.mark.parametrize(
    ("method", "variable"),
    [
        ("admin_dsn", "POSTGRES_PASSWORD"),
        ("app_dsn", "APP_DB_PASSWORD"),
        ("api_dsn", "API_DB_PASSWORD"),
    ],
)
def test_missing_password_raises_config_error(
    clean_settings_env: pytest.MonkeyPatch, method: str, variable: str
) -> None:
    settings = load_settings()

    with pytest.raises(ConfigError) as excinfo:
        getattr(settings, method)()

    assert str(excinfo.value) == f"{variable} is not set"


def test_load_settings_is_not_cached(clean_settings_env: pytest.MonkeyPatch) -> None:
    clean_settings_env.setenv("LOG_LEVEL", "DEBUG")
    assert load_settings().log_level == "DEBUG"

    clean_settings_env.setenv("LOG_LEVEL", "ERROR")
    assert load_settings().log_level == "ERROR"


def test_settings_are_frozen(clean_settings_env: pytest.MonkeyPatch) -> None:
    settings = load_settings()
    field = "log_level"

    with pytest.raises(ValidationError):
        setattr(settings, field, "DEBUG")

    assert isinstance(settings, Settings)
