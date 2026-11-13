"""Task 3.2: the compose `worker` service and the image's optional local-STT build (static)."""

import re

from tests.support import compose_services, flatten, read_repo_file

APP_ONLY_ENV = ("APP_DB_PASSWORD", "POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB")
ADMIN_ENV = ("POSTGRES_PASSWORD", "POSTGRES_USER", "API_DB_PASSWORD")
STT_ENV = ("TRANSCRIPT_KEY", "STT_PROVIDER", "GROQ_API_KEY")


def _services() -> dict[str, str]:
    return compose_services(read_repo_file("docker-compose.yml"))


def _top_level_volumes(text: str) -> str:
    return text.split("\nvolumes:", 1)[1]


def test_worker_service_uses_only_app_credentials() -> None:
    block = _services()["worker"]

    assert re.search(r"target:\s*[\"']?app\b", block)
    for variable in (*APP_ONLY_ENV, *STT_ENV):
        assert variable in block, variable
    for variable in ADMIN_ENV:
        assert variable not in block, f"worker must not receive {variable}"
    assert "ports" not in block


def test_worker_service_runs_the_worker_after_ingest() -> None:
    text = read_repo_file("docker-compose.yml")
    block = _services()["worker"]

    assert "python -m voxrelay.cli worker" in flatten(block)
    assert "ingest" in block.split("depends_on", 1)[1]
    assert "service_completed_successfully" in block
    assert "stop_grace_period" in block
    assert "${RECORDINGS_DIR:-./samples/recordings}:/app/recordings:ro" in block
    assert "whisper_models:/models" in block
    assert "whisper_models:" in _top_level_volumes(text)


def test_worker_service_restarts_and_gets_time_to_finish_a_step() -> None:
    block = _services()["worker"]

    assert re.search(r"restart:\s*unless-stopped", block)
    assert re.search(r"stop_grace_period:\s*60s", block)
    assert "HF_HOME" in block
    assert "/models/hf" in block


def test_worker_service_builds_with_the_local_stt_switch() -> None:
    block = _services()["worker"]
    dockerfile = read_repo_file("Dockerfile")

    assert "LOCAL_STT" in block
    assert re.search(r"(?m)^ARG LOCAL_STT=0\b", dockerfile)
    assert "--extra local-stt" in dockerfile


def test_tests_service_never_gets_a_groq_key() -> None:
    block = _services()["tests"]

    assert "GROQ_API_KEY" not in block
