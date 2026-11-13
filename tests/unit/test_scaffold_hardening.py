"""Task 1.1 (builder): reviewer-driven hardening of the scaffold, pinned as static checks."""

import re
import tomllib

import pytest

from tests.support import read_repo_file

APP_UID_GID = "10001"
SECRET_BEARING_IGNORES = [".env", ".env.*", "!.env.example"]


def _stages(dockerfile: str) -> dict[str, str]:
    """Split a Dockerfile into {stage name: instructions}; comment lines are dropped."""
    code = "\n".join(line for line in dockerfile.splitlines() if not line.lstrip().startswith("#"))
    stages: dict[str, str] = {}
    for chunk in re.split(r"(?m)^FROM\s+", code)[1:]:
        match = re.match(r"\S+\s+AS\s+(\S+)", chunk, re.IGNORECASE)
        if match:
            stages[match.group(1).lower()] = chunk
    return stages


def _patterns(name: str) -> list[str]:
    return [line.strip() for line in read_repo_file(name).splitlines() if line.strip()]


def test_uv_cache_is_never_written_into_the_image() -> None:
    text = read_repo_file("Dockerfile")

    assert re.search(r"\bUV_NO_CACHE\s*[= ]\s*1\b", text)


@pytest.mark.parametrize("target", ["app", "test"])
def test_home_is_set_only_after_the_last_dependency_sync(target: str) -> None:
    stages = _stages(read_repo_file("Dockerfile"))
    body = stages[target]

    last_sync = max(match.start() for match in re.finditer(r"uv sync", body))
    home = re.search(r"\bHOME\s*[= ]\s*/tmp\b", body)

    assert home is not None, f"stage {target} must set HOME=/tmp"
    assert home.start() > last_sync, "HOME=/tmp before the sync would bake uv state into /tmp"


def test_base_stage_does_not_set_home() -> None:
    base = _stages(read_repo_file("Dockerfile"))["base"]

    assert not re.search(r"\bHOME\s*[= ]", base)


def test_app_user_and_group_share_the_fixed_id() -> None:
    text = read_repo_file("Dockerfile")

    assert re.search(rf"groupadd\b[^\n]*--gid {APP_UID_GID}\b", text)
    assert re.search(rf"useradd\b[^\n]*--uid {APP_UID_GID}\b[^\n]*--gid {APP_UID_GID}\b", text)
    assert "--user-group" not in text


@pytest.mark.parametrize("name", [".gitignore", ".dockerignore"])
def test_env_variants_are_ignored_except_the_example(name: str) -> None:
    patterns = _patterns(name)

    for expected in SECRET_BEARING_IGNORES:
        assert expected in patterns, expected
    assert patterns.index("!.env.example") > patterns.index(".env.*")


def test_manifest_is_bind_mounted_not_baked_into_the_image() -> None:
    assert "manifest.json" in _patterns(".dockerignore")


def test_build_backend_is_pinned_exactly() -> None:
    requires = tomllib.loads(read_repo_file("pyproject.toml"))["build-system"]["requires"]

    assert any(re.fullmatch(r"hatchling==\d+(\.\d+)+", spec) for spec in requires), requires


def test_ruff_flags_logging_format_calls() -> None:
    select = tomllib.loads(read_repo_file("pyproject.toml"))["tool"]["ruff"]["lint"]["select"]

    assert "G" in select


def test_every_dependency_sync_removes_uvs_temp_lock_file() -> None:
    joined = re.sub(r"\\\n\s*", " ", read_repo_file("Dockerfile"))  # fold line continuations
    sync_lines = re.findall(r"(?m)^RUN uv sync[^\n]*", joined)

    assert sync_lines
    assert all("rm -f /tmp/uv-*.lock" in line for line in sync_lines), sync_lines
