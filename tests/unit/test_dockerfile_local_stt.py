"""Task 3.2 (builder's additions): the image's `LOCAL_STT` build switch accepts "", 0 and 1 only.

Anything else (`yes`, `true`, `2`) would silently build the image without faster-whisper while the
operator believes it has it. Each stage that reads the switch checks it first and fails the build
with `LOCAL_STT must be 0 or 1`; the check is a one-line `RUN` that these tests execute with `sh`.
"""

import re
import subprocess

import pytest

from tests.support import read_repo_file

GUARD_RE = re.compile(r'(?m)^RUN (case "\$LOCAL_STT" in .*esac)$')
MESSAGE = "LOCAL_STT must be 0 or 1"


def _stage(name: str) -> str:
    chunks = re.split(r"(?m)^FROM\s+", read_repo_file("Dockerfile"))[1:]
    for chunk in chunks:
        if re.match(rf"\S+\s+AS\s+{name}\b", chunk, re.IGNORECASE):
            return chunk
    raise AssertionError(f"no stage {name}")


def _run_guard(stage: str, value: str) -> subprocess.CompletedProcess[str]:
    match = GUARD_RE.search(_stage(stage))
    assert match is not None, f"stage {stage} has no LOCAL_STT guard"
    return subprocess.run(  # noqa: S603 - a fixed shell and one line of our own Dockerfile
        ["/bin/sh", "-c", match.group(1)],
        env={"LOCAL_STT": value, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("stage", ["app", "test"])
def test_the_guard_runs_before_the_first_dependency_sync(stage: str) -> None:
    body = _stage(stage)

    guard = GUARD_RE.search(body)

    assert guard is not None
    assert guard.start() < body.index("uv sync")
    assert re.search(r"(?m)^ARG LOCAL_STT=0$", body[: guard.start()])


@pytest.mark.parametrize("stage", ["app", "test"])
@pytest.mark.parametrize("value", ["", "0", "1"])
def test_the_guard_accepts_empty_zero_and_one(stage: str, value: str) -> None:
    result = _run_guard(stage, value)

    assert result.returncode == 0
    assert result.stderr == ""


@pytest.mark.parametrize("stage", ["app", "test"])
@pytest.mark.parametrize("value", ["yes", "true", "2", "01", "1 ", "-1", "0\n1", "local"])
def test_the_guard_refuses_anything_else(stage: str, value: str) -> None:
    result = _run_guard(stage, value)

    assert result.returncode != 0
    assert result.stderr.strip() == MESSAGE
