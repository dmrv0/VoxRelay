"""Task 1.3: compose `ingest` / `cli` services and their read-only mounts (static contract)."""

import re

import pytest

from tests.support import compose_services, flatten, read_repo_file

MOUNTS = (
    "${MANIFEST_PATH:-./samples/manifest.json}:/app/manifest.json:ro",
    "${RECORDINGS_DIR:-./samples/recordings}:/app/recordings:ro",
)
MANIFEST_USERS = 2  # ingest, cli
RECORDINGS_USERS = 3  # ingest, worker, cli
APP_ONLY_ENV = ("APP_DB_PASSWORD", "POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB")
ADMIN_ENV = ("POSTGRES_PASSWORD", "POSTGRES_USER", "API_DB_PASSWORD")


def _services() -> dict[str, str]:
    return compose_services(read_repo_file("docker-compose.yml"))


@pytest.mark.parametrize("service", ["ingest", "cli"])
def test_ingest_and_cli_use_only_the_app_credentials(service: str) -> None:
    block = _services()[service]

    assert re.search(r"target:\s*[\"']?app\b", block)
    for variable in APP_ONLY_ENV:
        assert variable in block, variable
    for variable in ADMIN_ENV:
        assert variable not in block, f"{service} must not receive {variable}"
    for mount in MOUNTS:
        assert mount in block, mount


def test_ingest_service_runs_after_migrate_with_the_acme_seed() -> None:
    block = _services()["ingest"]

    assert "python -m voxrelay.cli ingest --seed-acme" in flatten(block)
    assert "migrate" in block
    assert "service_completed_successfully" in block


def test_cli_service_is_opt_in_with_the_cli_entrypoint() -> None:
    block = _services()["cli"]

    assert "profiles" in block
    assert re.search(r"\bcli\b", block.split("profiles", 1)[1][:60]), "cli needs profile `cli`"
    assert "entrypoint" in block
    assert "python -m voxrelay.cli" in flatten(block)


def test_tests_service_pins_the_tracked_samples_not_the_configured_input() -> None:
    block = _services()["tests"]

    code = "\n".join(line for line in block.splitlines() if not line.strip().startswith("#"))
    assert "MANIFEST_PATH" not in code
    assert "RECORDINGS_DIR" not in code
    assert ":/app/manifest.json" not in block
    assert ":/app/recordings" not in block
    assert "./crm-mock:/app/crm-mock:ro" in block


def test_input_defaults_to_the_tracked_samples() -> None:
    text = read_repo_file("docker-compose.yml")

    assert (
        text.count("${MANIFEST_PATH:-./samples/manifest.json}:/app/manifest.json:ro")
        == MANIFEST_USERS
    )
    assert (
        text.count("${RECORDINGS_DIR:-./samples/recordings}:/app/recordings:ro") == RECORDINGS_USERS
    )
    assert "./manifest.json" not in text
    assert "./recordings:" not in text
    example = read_repo_file(".env.example")
    assert re.search(r"^MANIFEST_PATH=$", example, re.MULTILINE)
    assert re.search(r"^RECORDINGS_DIR=$", example, re.MULTILINE)
