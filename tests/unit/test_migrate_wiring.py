"""Task 1.2: compose `migrate` service and the CI coverage gate (static contract)."""

import re

from tests.support import compose_services, flatten, read_repo_file

MIGRATE_ENV = (
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "APP_DB_PASSWORD",
    "API_DB_PASSWORD",
)


def test_compose_migrate_service() -> None:
    migrate = compose_services(read_repo_file("docker-compose.yml"))["migrate"]

    assert re.search(r"target:\s*[\"']?app\b", migrate)
    assert "python -m voxrelay.db.migrate" in flatten(migrate)
    assert "service_healthy" in migrate
    for variable in MIGRATE_ENV:
        assert variable in migrate, variable
    assert not re.search(r"^\s*ports\s*:", migrate, re.MULTILINE)


def test_ci_runs_the_coverage_gate_after_pytest() -> None:
    text = read_repo_file("scripts/ci.sh")

    assert "check_coverage.py" in text
    assert text.find("pytest") < text.find("check_coverage.py")
