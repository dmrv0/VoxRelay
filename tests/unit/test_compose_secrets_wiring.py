"""One-command start: compose needs no `.env`; secrets come from the `secrets` service (static).

Task 7.1: a third volume `secrets_api` (only `API_DB_PASSWORD`) feeds the new `api` service.
"""

import re

from tests.support import compose_services, flatten, read_repo_file

WRAPPER = "/with-secrets.sh"
APP_MOUNT = "secrets_app:/run/voxrelay-secrets-app:ro"
ADMIN_MOUNT = "secrets_admin:/run/voxrelay-secrets-admin:ro"
API_MOUNT = "secrets_api:/run/voxrelay-secrets-api:ro"
APP_FILE = "/run/voxrelay-secrets-app/runtime.env"
ADMIN_FILE = "/run/voxrelay-secrets-admin/runtime.env"
API_FILE = "/run/voxrelay-secrets-api/runtime.env"
APP_CONSUMERS = ("ingest", "worker", "cli")
ADMIN_CONSUMERS = ("postgres", "migrate", "tests")
API_CONSUMERS = ("api",)
CONSUMERS = (*ADMIN_CONSUMERS, *APP_CONSUMERS, *API_CONSUMERS)
SECRET_VARS = ("POSTGRES_PASSWORD", "APP_DB_PASSWORD", "API_DB_PASSWORD", "TRANSCRIPT_KEY")
NEEDS = {
    "postgres": {"POSTGRES_PASSWORD"},
    "migrate": {"POSTGRES_PASSWORD", "APP_DB_PASSWORD", "API_DB_PASSWORD"},
    "ingest": {"APP_DB_PASSWORD", "TRANSCRIPT_KEY"},
    "worker": {"APP_DB_PASSWORD", "TRANSCRIPT_KEY"},
    "cli": {"APP_DB_PASSWORD"},
    "tests": {"POSTGRES_PASSWORD", "APP_DB_PASSWORD", "API_DB_PASSWORD"},
    "api": {"API_DB_PASSWORD"},
}


def _text() -> str:
    return read_repo_file("docker-compose.yml")


def _services() -> dict[str, str]:
    return compose_services(_text())


def _code(block: str) -> str:
    """The block without comment-only lines, so prose in a comment cannot decide an assertion."""
    return "\n".join(line for line in block.splitlines() if not line.lstrip().startswith("#"))


def _env_lines(block: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for match in re.finditer(r"^\s+([A-Z][A-Z0-9_]*):\s*(.*?)\s*$", block, re.MULTILINE):
        found[match.group(1)] = match.group(2)
    return found


def test_no_variable_is_required_to_start() -> None:
    text = _text()

    assert ":?" not in text
    assert "run scripts/init-env.sh" not in text


def test_database_name_and_user_have_defaults() -> None:
    text = _text()

    assert "${POSTGRES_DB:-voxrelay}" in text
    assert "${POSTGRES_USER:-voxrelay_admin}" in text
    assert "${POSTGRES_DB}" not in text.replace("$${POSTGRES_DB}", "")
    assert "${POSTGRES_USER}" not in text.replace("$${POSTGRES_USER}", "")


def test_secrets_service_is_a_one_shot_that_writes_the_volume() -> None:
    block = _services()["secrets"]

    assert re.search(r"target:\s*app\b", block)
    assert "voxrelay.runtime_secrets" in flatten(block)
    assert re.search(r"user:\s*[\"']?0:0", block), "needs root to own the named volume's file"
    assert "secrets_admin:/run/voxrelay-secrets-admin\n" in block + "\n"
    assert "secrets_app:/run/voxrelay-secrets-app\n" in block + "\n"
    assert "secrets_api:/run/voxrelay-secrets-api\n" in block + "\n"
    assert ":ro" not in block.split("volumes:", 1)[1].split("\n\n", 1)[0].split("command", 1)[0]
    assert re.search(r"cap_drop:\s*\[ALL\]", block)
    assert re.search(r"cap_add:\s*\[CHOWN, FOWNER, DAC_READ_SEARCH\]", block)
    assert "no-new-privileges:true" in block
    for variable in SECRET_VARS:
        assert variable not in block, f"secrets service must not receive {variable}"
    assert "GROQ_API_KEY" not in block


def test_all_three_secrets_volumes_are_declared_and_the_single_one_is_gone() -> None:
    declared = _text().split("\nvolumes:", 1)[1]

    assert re.search(r"^\s+secrets_admin:\s*$", declared, re.MULTILINE)
    assert re.search(r"^\s+secrets_app:\s*$", declared, re.MULTILINE)
    assert re.search(r"^\s+secrets_api:\s*$", declared, re.MULTILINE)
    assert not re.search(r"^\s+secrets:\s*$", declared, re.MULTILINE)


def test_every_consumer_waits_for_the_secrets_service() -> None:
    for name in CONSUMERS:
        block = _services()[name]
        assert re.search(r"secrets:\s*\n\s+condition:\s*service_completed_successfully", block), (
            name
        )


def test_app_containers_never_mount_the_admin_volume() -> None:
    for name in APP_CONSUMERS:
        block = _services()[name]
        assert "secrets_admin" not in block, name
        assert "voxrelay-secrets-admin" not in block, name
        assert "secrets_api" not in block, name
        assert APP_MOUNT in block, name
        assert f"VOXRELAY_SECRETS_FILE: {APP_FILE}" in block, name


def test_admin_containers_mount_only_the_admin_volume() -> None:
    for name in ADMIN_CONSUMERS:
        block = _services()[name]
        assert ADMIN_MOUNT in block, name
        assert "secrets_app" not in block, name
        assert "secrets_api" not in block, name
        assert f"VOXRELAY_SECRETS_FILE: {ADMIN_FILE}" in block, name


def test_no_other_service_mounts_a_secrets_volume() -> None:
    for name, block in _services().items():
        if name not in (*CONSUMERS, "secrets"):
            assert "secrets_" not in block, name


def test_every_consumer_mounts_secrets_read_only_and_the_wrapper() -> None:
    for name in CONSUMERS:
        block = _services()[name]
        assert [APP_MOUNT in block, ADMIN_MOUNT in block, API_MOUNT in block].count(True) == 1, name
        assert f"./scripts/with-secrets.sh:{WRAPPER}:ro" in block, name
        assert "sh" in flatten(block) and WRAPPER in flatten(block), name


def test_wrapper_is_the_entrypoint_of_every_consumer() -> None:
    expected = {
        "postgres": "sh /with-secrets.sh docker-entrypoint.sh",
        "migrate": "sh /with-secrets.sh",
        "ingest": "sh /with-secrets.sh",
        "worker": "sh /with-secrets.sh",
        "cli": "sh /with-secrets.sh python -m voxrelay.cli",
        "tests": "sh /with-secrets.sh",
        "api": "sh /with-secrets.sh",
    }
    for name, prefix in expected.items():
        entry = re.search(r"entrypoint:\s*(\[[^\]]*\])", _services()[name])
        assert entry, name
        assert flatten(entry.group(1)).startswith(prefix), name


def test_postgres_keeps_its_default_command() -> None:
    block = _services()["postgres"]

    assert re.search(r"command:\s*\[\s*\"postgres\"\s*\]", block)
    assert "pg_isready" in block


def test_each_service_declares_only_the_secrets_it_needs_as_empty_defaults() -> None:
    for name, needed in NEEDS.items():
        declared = {
            key: val for key, val in _env_lines(_services()[name]).items() if key in SECRET_VARS
        }
        assert set(declared) == needed, name
        for key, value in declared.items():
            assert value == "${" + key + ":-}", f"{name}.{key}"


def test_secret_values_never_appear_as_literals() -> None:
    assert not re.search(r"(PASSWORD|KEY):\s*[\"']?[A-Za-z0-9+/]{16,}", _text())


def test_api_mounts_only_the_api_secrets_volume_read_only() -> None:
    block = _code(_services()["api"])

    assert API_MOUNT in block
    assert f"VOXRELAY_SECRETS_FILE: {API_FILE}" in block
    assert "secrets_admin" not in block
    assert "voxrelay-secrets-admin" not in block
    assert "secrets_app" not in block
    assert "voxrelay-secrets-app" not in block
    assert f"./scripts/with-secrets.sh:{WRAPPER}:ro" in block


def test_no_other_service_mounts_the_api_secrets_volume() -> None:
    for name, block in _services().items():
        if name not in ("api", "secrets"):
            assert "secrets_api" not in block, name
            assert "voxrelay-secrets-api" not in block, name


def test_api_declares_only_the_api_database_password() -> None:
    block = _code(_services()["api"])
    declared = {key for key in _env_lines(block) if key in SECRET_VARS}

    assert declared == {"API_DB_PASSWORD"}
    for forbidden in ("POSTGRES_PASSWORD", "APP_DB_PASSWORD", "TRANSCRIPT_KEY", "GROQ_API_KEY"):
        assert forbidden not in block, forbidden
    assert "recordings" not in block, "the read-only API has no use for the audio files"


def test_api_is_published_on_loopback_port_8000_only() -> None:
    block = _code(_services()["api"])

    assert re.search(r"ports:\s*\n\s*-\s*[\"']127\.0\.0\.1:8000:8000[\"']", block)
    assert block.count("8000:8000") == 1
    assert "0.0.0.0:8000" not in block.replace('"0.0.0.0", "--port"', "")


def test_api_is_started_by_a_plain_up_through_the_app_image() -> None:
    block = _code(_services()["api"])

    assert re.search(r"target:\s*app\b", block)
    assert re.search(r"pull_policy:\s*build", block)
    assert "profiles" not in block, "`docker compose up` must start the API"
    assert re.search(r"restart:\s*unless-stopped", block)
    assert re.search(r"migrate:\s*\n\s+condition:\s*service_completed_successfully", block)
    assert re.search(r"secrets:\s*\n\s+condition:\s*service_completed_successfully", block)
    assert re.search(r"POSTGRES_HOST:\s*postgres", block)
    assert "POSTGRES_USER" not in block, "the API logs in as voxrelay_api, never the superuser"


def test_api_command_runs_uvicorn_on_the_app_factory_without_access_log() -> None:
    block = _code(_services()["api"])
    command = re.search(r"command:\s*(\[[^\]]*\])", block)

    assert command
    assert flatten(command.group(1)) == (
        "uvicorn voxrelay.api.app:create_app --factory --host 0.0.0.0 --port 8000 --no-access-log"
    )


def test_api_has_a_health_check_on_the_health_route() -> None:
    block = _code(_services()["api"])

    assert "healthcheck:" in block
    assert "urllib.request" in block
    assert "127.0.0.1:8000/health" in block


def test_api_drops_all_capabilities_and_cannot_gain_privileges() -> None:
    block = _code(_services()["api"])

    assert re.search(r"cap_drop:\s*\[\s*ALL\s*\]", block)
    assert re.search(r"security_opt:\s*\[\s*[\"']no-new-privileges:true[\"']\s*\]", block)
