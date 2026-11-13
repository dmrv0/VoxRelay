"""Environment-only settings.

Configuration comes from process environment variables and nowhere else: no `.env` file is read
by the application (`scripts/init-env.sh` creates one for `docker compose`, which injects it as
environment). Empty strings count as "not set". Secret values never appear in `repr()`, in
validation errors or in `ConfigError` messages.
"""

import base64
from typing import Literal, Self

from psycopg.conninfo import make_conninfo
from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

TRANSCRIPT_KEY_BYTES = 32
APP_ROLE = "voxrelay_app"
API_ROLE = "voxrelay_api"


class ConfigError(Exception):
    """A required setting is missing. The message names the variable, never its value."""


class Settings(BaseSettings):
    """Typed view of the environment. Immutable once loaded."""

    model_config = SettingsConfigDict(
        env_file=None,
        env_ignore_empty=True,
        hide_input_in_errors=True,
        frozen=True,
    )

    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "voxrelay"
    postgres_user: str = "voxrelay_admin"
    postgres_password: SecretStr | None = None
    app_db_password: SecretStr | None = None
    api_db_password: SecretStr | None = None

    stt_provider: Literal["groq", "local", "fake"] = "groq"
    groq_api_key: SecretStr | None = None
    stt_model: str = "whisper-large-v3"
    local_whisper_model: str = "small"

    llm_provider: Literal["groq", "fake", "demo"] = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_name_model: str = "openai/gpt-oss-20b"

    transcript_key: SecretStr | None = None
    transcript_key_id: str = "k1"

    crm_base_url: str = "http://crm-mock:8080"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @field_validator("transcript_key")
    @classmethod
    def _transcript_key_is_32_bytes(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        try:
            decoded = base64.b64decode(value.get_secret_value(), validate=True)
        except ValueError:
            raise ValueError("TRANSCRIPT_KEY must be valid base64") from None
        if len(decoded) != TRANSCRIPT_KEY_BYTES:
            raise ValueError(f"TRANSCRIPT_KEY must decode to exactly {TRANSCRIPT_KEY_BYTES} bytes")
        return value

    @model_validator(mode="after")
    def _demo_llm_needs_the_fake_stt(self) -> Self:
        """`demo` returns one fixed extraction for every call: only for synthetic text.

        With a real speech provider it would turn real calls into invented CRM records.
        """
        if self.llm_provider == "demo" and self.stt_provider != "fake":
            raise ConfigError("LLM_PROVIDER is not allowed with the configured STT_PROVIDER")
        return self

    def admin_dsn(self, database: str | None = None) -> str:
        """Connection string for the database superuser (migrations, test harness)."""
        return self._dsn(self.postgres_user, self.postgres_password, "POSTGRES_PASSWORD", database)

    def app_dsn(self, database: str | None = None) -> str:
        """Connection string for the worker role `voxrelay_app`."""
        return self._dsn(APP_ROLE, self.app_db_password, "APP_DB_PASSWORD", database)

    def api_dsn(self, database: str | None = None) -> str:
        """Connection string for the tenant-facing API role `voxrelay_api`."""
        return self._dsn(API_ROLE, self.api_db_password, "API_DB_PASSWORD", database)

    def _dsn(
        self, user: str, password: SecretStr | None, variable: str, database: str | None
    ) -> str:
        if password is None:
            raise ConfigError(f"{variable} is not set")
        return make_conninfo(
            host=self.postgres_host,
            port=self.postgres_port,
            dbname=database or self.postgres_db,
            user=user,
            password=password.get_secret_value(),
        )


def load_settings() -> Settings:
    """Read the settings from the current environment. Not cached: tests change the env."""
    return Settings()
