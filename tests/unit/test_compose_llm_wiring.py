"""Task 4.2: the compose `worker` and `ingest` services carry the masking settings (static)."""

import re

from tests.support import compose_services, read_repo_file

ADMIN_ENV = ("POSTGRES_PASSWORD", "POSTGRES_USER", "API_DB_PASSWORD")


def _services() -> dict[str, str]:
    return compose_services(read_repo_file("docker-compose.yml"))


def test_worker_service_gets_llm_settings() -> None:
    block = _services()["worker"]

    assert re.search(r"LLM_PROVIDER:\s*\$\{LLM_PROVIDER:-groq\}", block)
    assert re.search(r"LLM_NAME_MODEL:\s*\$\{LLM_NAME_MODEL:-openai/gpt-oss-20b\}", block)
    assert "GROQ_API_KEY" in block


def test_ingest_service_gets_the_transcript_key_only() -> None:
    block = _services()["ingest"]

    assert "TRANSCRIPT_KEY" in block
    assert "TRANSCRIPT_KEY_ID" in block
    assert "GROQ_API_KEY" not in block
    for variable in ADMIN_ENV:
        assert variable not in block, f"ingest must not receive {variable}"
