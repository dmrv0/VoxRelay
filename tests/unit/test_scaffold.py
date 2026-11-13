"""Task 1.1: the scaffold's static contract (pyproject, Dockerfile, compose, ignore files, ci.sh).

These read repository files as text/TOML (no YAML dependency) and pin the values the brief names
explicitly, in particular the security decisions: Postgres is never published and the CRM mock is
published on 127.0.0.1 only.
"""

import re
import tomllib
from typing import Any

import pytest

from tests.support import compose_services, flatten, read_repo_file

RUFF_SELECT = {"E", "F", "W", "I", "B", "UP", "S", "T20", "C90", "PL", "RUF"}
MAX_COMPLEXITY = 10
MAX_STATEMENTS = 50
LINE_LENGTH = 100
GITIGNORE_REQUIRED = [
    ".env",
    ".coverage",
    ".coverage.*",
    "coverage.json",
    "htmlcov/",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".hypothesis/",
    "*.egg-info/",
    "dist/",
    "crm-mock/state.json",
]
DOCKERIGNORE_REQUIRED = [".env", ".git", "recordings/", "crm-mock/", "local/", "docs/"]
MYPY_FILES = ["src", "tests", "scripts", "crm-mock/server.py", "crm-mock/make_calendar.py"]
DOCKER_ENV = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "COVERAGE_FILE": "/tmp/.coverage",  # noqa: S108
    "MYPY_CACHE_DIR": "/tmp/mypy_cache",  # noqa: S108
    "RUFF_CACHE_DIR": "/tmp/ruff_cache",  # noqa: S108
}


def _runs_as_non_root(dockerfile: str, target: str) -> bool:
    """True if the stage `target`, or a stage it inherits from, sets `USER 10001`."""
    stages: dict[str, tuple[str, str]] = {}
    for chunk in re.split(r"(?m)^FROM\s+", dockerfile)[1:]:
        head = chunk.splitlines()[0]
        match = re.match(r"(\S+)(?:\s+AS\s+(\S+))?", head, re.IGNORECASE)
        if match and match.group(2):
            stages[match.group(2).lower()] = (match.group(1).lower(), chunk)
    name: str | None = target
    while name in stages:
        parent, body = stages[name]
        if re.search(r"(?m)^USER\s+10001\b", body):
            return True
        name = parent
    return False


def _pyproject() -> dict[str, Any]:
    return tomllib.loads(read_repo_file("pyproject.toml"))


def _lines(name: str) -> list[str]:
    return [line.strip() for line in read_repo_file(name).splitlines()]


def _dep_names(specs: list[str]) -> list[str]:
    return [spec.replace(" ", "").lower() for spec in specs]


def test_pyproject_project_metadata() -> None:
    data = _pyproject()
    project = data["project"]

    assert project["name"] == "voxrelay"
    assert project["version"] == "0.1.0"
    assert project["requires-python"] == "==3.12.*"
    assert data["build-system"]["build-backend"] == "hatchling.build"
    deps = _dep_names(project["dependencies"])
    for expected in ("pydantic>=2.9", "pydantic-settings>=2.6", "psycopg[binary]>=3.2"):
        assert any(dep.startswith(expected) for dep in deps), expected


def test_pyproject_dev_group_has_the_tooling() -> None:
    dev = _dep_names(_pyproject()["dependency-groups"]["dev"])

    for tool in ("pytest", "pytest-cov", "ruff", "mypy"):
        assert any(re.match(rf"{re.escape(tool)}(?![\w-])", dep) for dep in dev), tool


def test_pyproject_ruff_config() -> None:
    ruff = _pyproject()["tool"]["ruff"]
    lint = ruff["lint"]

    assert ruff["line-length"] == LINE_LENGTH
    assert ruff["target-version"] == "py312"
    assert RUFF_SELECT <= set(lint["select"])
    assert lint["mccabe"]["max-complexity"] == MAX_COMPLEXITY
    assert lint["pylint"]["max-statements"] == MAX_STATEMENTS
    assert "S101" in lint["per-file-ignores"]["tests/**"]


def test_pyproject_mypy_config() -> None:
    mypy = _pyproject()["tool"]["mypy"]

    assert mypy["strict"] is True
    assert mypy["files"] == MYPY_FILES
    assert "pydantic.mypy" in mypy["plugins"]


def test_pyproject_pytest_config() -> None:
    ini = _pyproject()["tool"]["pytest"]["ini_options"]
    addopts = ini["addopts"]
    options = addopts if isinstance(addopts, str) else " ".join(addopts)

    assert ini["testpaths"] == ["tests"]
    for flag in (
        "--strict-markers",
        "--cov=voxrelay",
        "--cov-branch",
        "--cov-report=term-missing",
        "--cov-report=json:/tmp/coverage.json",
        "--cov-fail-under=80",
    ):
        assert flag in options, flag
    assert ini["cache_dir"] == "/tmp/pytest_cache"  # noqa: S108
    assert ini["filterwarnings"][0] == "error"
    assert any(marker.startswith("db") for marker in ini["markers"])


@pytest.mark.parametrize("entry", GITIGNORE_REQUIRED)
def test_gitignore_lists_entry(entry: str) -> None:
    assert entry in _lines(".gitignore")


@pytest.mark.parametrize("entry", DOCKERIGNORE_REQUIRED)
def test_dockerignore_lists_entry(entry: str) -> None:
    patterns = {line.rstrip("/") for line in _lines(".dockerignore")}

    assert entry.rstrip("/") in patterns


def test_dockerfile_contract() -> None:
    text = read_repo_file("Dockerfile")

    assert re.search(r"^FROM\s+python:3\.12\S*-slim\b", text, re.MULTILINE)
    assert re.search(r"ghcr\.io/astral-sh/uv:\d+\.\d+", text), "uv must be version-pinned"
    assert "uv:latest" not in text
    sync_lines = re.findall(r"uv sync[^\n]*", text)
    assert all("--frozen" in line for line in sync_lines)
    assert any("--no-dev" in line or "--no-default-groups" in line for line in sync_lines)
    assert any("--no-dev" not in line and "--no-default-groups" not in line for line in sync_lines)
    for target in ("app", "test"):
        assert re.search(rf"\bAS\s+{target}\b", text, re.IGNORECASE), target
    for target in ("app", "test"):
        assert _runs_as_non_root(text, target), f"stage {target} must run as uid 10001"
    for name, value in DOCKER_ENV.items():
        assert re.search(rf"\b{name}\s*[= ]\s*{re.escape(value)}\b", text), name


def test_compose_postgres_is_private_and_persistent() -> None:
    postgres = compose_services(read_repo_file("docker-compose.yml"))["postgres"]

    assert re.search(r"image:\s*[\"']?postgres:16\b", postgres)
    assert not re.search(r"^\s*ports\s*:", postgres, re.MULTILINE), "postgres must not be published"
    assert "pg_data" in postgres
    assert "pg_isready" in postgres
    for variable in ("POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD"):
        assert f"{variable}: ${{{variable}:-" in postgres, variable


def test_compose_crm_mock_is_localhost_only_and_chaotic() -> None:
    crm = compose_services(read_repo_file("docker-compose.yml"))["crm-mock"]

    assert "./crm-mock" in crm
    assert re.search(r"CHAOS\W+[\"']?1\b", crm)
    assert "crm_state:/data" in crm
    assert "/health" in crm
    assert "127.0.0.1:8080:8080" in crm
    assert not re.search(r"(?<!127\.0\.0\.1:)\b8080:8080", crm), "must not bind other interfaces"


def test_compose_tests_service_runs_ci_after_postgres_is_healthy() -> None:
    text = read_repo_file("docker-compose.yml")
    tests = compose_services(text)["tests"]

    assert re.search(r"target:\s*[\"']?test\b", tests)
    assert "profiles" in tests
    assert re.search(r"\btest\b", tests.split("profiles", 1)[1][:80]), "tests needs profile `test`"
    assert "service_healthy" in tests
    assert "bash scripts/ci.sh" in flatten(tests)
    assert "env_file" not in text, "no blanket env_file: each service lists what it needs"
    assert "\nvolumes:" in text, "named volumes must be declared at top level"
    declared = text.split("\nvolumes:", 1)[1]
    for volume in ("pg_data", "crm_state"):
        assert f"{volume}:" in declared, volume


def test_ci_script_fails_fast_and_runs_every_gate_in_order() -> None:
    text = read_repo_file("scripts/ci.sh")
    commands = ["ruff check", "ruff format --check", "mypy", "pytest"]

    assert re.search(r"^set -[a-z]*e", text, re.MULTILINE)
    positions = [text.find(command) for command in commands]
    assert all(position >= 0 for position in positions), positions
    assert positions == sorted(positions)
