"""Task 8.1 (D2): safety of `scripts/drills.sh` and `scripts/smoke.sh`, with a stubbed `docker`.

No real compose ever runs: a stand-in `docker` (tests/fakes/docker_stub.py) first on `PATH` logs
every call. The scripts are copied into a throw-away tree named `voxrelay-main`, so the default
compose project is `voxrelay-main` (a name that passes the `voxrelay-` pattern, which proves the
default-project refusal is a rule of its own).

Interface these tests rely on (the brief does not name them; the builder follows them):
- `DRILL_TIMEOUT_S`: seconds every "wait until ..." loop of both scripts gives up after (default
  600); `DRILL_POLL_S`: seconds between polls (default a few). A timed-out wait exits non-zero with
  a message that says "timed out".
- The default-project pre-flight runs before any compose call, through plain `docker ps` (or
  `docker container ls`), never through a compose call for the default project; its refusal
  message contains `docker compose stop`.

Everything is synthetic: the operator's "keys" below are sentinels.
"""

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from tests.fakes import docker_stub
from tests.fakes.docker_stub import Call
from tests.support import REPO_ROOT

SCRIPTS_DIR = REPO_ROOT / "scripts"
DRILLS = "drills.sh"
SMOKE = "smoke.sh"
BOTH = (DRILLS, SMOKE)
DEFAULT_PROJECT = "voxrelay-main"
DRILL_PROJECT = "voxrelay-drill"
BASH = "/bin/bash"
TIMEOUT_S = "2"
SUBPROCESS_TIMEOUT_S = 90
SENTINEL_KEYS = {"GROQ_API_KEY": "gsk_synthetic_sentinel", "TRANSCRIPT_KEY": "c3ludGhldGlj"}
MODIFYING = frozenset({"up", "down", "kill", "stop", "rm", "restart", "run", "exec", "build"})
EXISTING_SCRIPTS = frozenset({"ci.sh", "e2e_chaos.sh", "init-env.sh", "with-secrets.sh"})

DRILL_ACTIONS = ("kill", "broken-key", "scale", "rerun", "all")


@dataclass(frozen=True)
class Run:
    """A finished script run; the scratch path is cut out of the text so it cannot match a rule."""

    result: subprocess.CompletedProcess[str]
    calls: list[Call]
    root: Path

    @property
    def stdout(self) -> str:
        return self.result.stdout.replace(str(self.root), "")

    @property
    def stderr(self) -> str:
        return self.result.stderr.replace(str(self.root), "")

    @property
    def output(self) -> str:
        return self.stdout + self.stderr

    @property
    def compose_calls(self) -> list[Call]:
        return [call for call in self.calls if call.is_compose]


def _tree(root: Path, name: str = DEFAULT_PROJECT) -> Path:
    """A copy of the scripts and compose file under `root/name` (the default project's name)."""
    tree = root / name
    shutil.copytree(SCRIPTS_DIR, tree / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    for extra in ("docker-compose.yml", ".env.example", "samples/manifest.json"):
        (tree / extra).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO_ROOT / extra, tree / extra)
    return tree


def _run(
    tmp_path: Path,
    script: str,
    args: Sequence[str],
    *,
    tree_name: str = DEFAULT_PROJECT,
    extra_env: Mapping[str, str] | None = None,
) -> Run:
    tree = _tree(tmp_path, tree_name)
    docker_stub.install(tmp_path / "bin")
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    log = tmp_path / "docker.log"
    env = {
        "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(scratch),
        "STUB_LOG": str(log),
        "STUB_DEFAULT": tree_name.lower(),
        "STUB_RUNNING": "",
        "DRILL_TIMEOUT_S": TIMEOUT_S,
        "DRILL_POLL_S": "1",
        **SENTINEL_KEYS,
        **(extra_env or {}),
    }
    result = subprocess.run(  # noqa: S603 - fixed interpreter, repo-owned script, test inputs
        [BASH, str(tree / "scripts" / script), *args],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
        timeout=SUBPROCESS_TIMEOUT_S,
    )
    return Run(result, docker_stub.read_calls(log), tmp_path)


def _invocations() -> list[tuple[str, list[str]]]:
    """Every script with the arguments of a full run on `DRILL_PROJECT`."""
    runs = [(DRILLS, ["-p", DRILL_PROJECT, action]) for action in DRILL_ACTIONS]
    return [*runs, (SMOKE, ["-p", DRILL_PROJECT]), (SMOKE, ["-p", DRILL_PROJECT, "--keep"])]


def _id(value: object) -> str:
    if isinstance(value, list):
        return " ".join(value) or "noargs"
    return str(value)


class _FullRuns:
    """Each full invocation runs once per module (a timed-out wait costs `DRILL_TIMEOUT_S`)."""

    def __init__(self, factory: pytest.TempPathFactory) -> None:
        self._factory = factory
        self._runs: dict[tuple[str, tuple[str, ...]], Run] = {}

    def __call__(self, script: str, args: Sequence[str], running: str = "") -> Run:
        key = (script, (*args, f"running={running}"))
        if key not in self._runs:
            root = self._factory.mktemp("drill")
            self._runs[key] = _run(root, script, args, extra_env={"STUB_RUNNING": running})
        return self._runs[key]


@pytest.fixture(scope="module")
def full_run(tmp_path_factory: pytest.TempPathFactory) -> _FullRuns:
    return _FullRuns(tmp_path_factory)


# --- the scripts exist ---------------------------------------------------------------------


@pytest.mark.parametrize("script", BOTH)
def test_drill_scripts_exist_as_strict_executable_bash(script: str) -> None:
    path = SCRIPTS_DIR / script
    assert path.is_file(), f"scripts/{script} does not exist yet"
    text = path.read_text(encoding="utf-8")

    assert os.access(path, os.X_OK)
    assert text.splitlines()[0] in ("#!/usr/bin/env bash", "#!/bin/bash")
    assert "set -euo pipefail" in text


# --- argument checks: nothing may reach docker ---------------------------------------------


def _assert_refused(run: Run) -> None:
    """The script itself said no: a failure exit (not 126/127: the script ran), docker untouched."""
    assert run.result.returncode not in (0, 126, 127), run.output
    assert "No such file" not in run.stderr
    assert run.stderr.strip() != ""
    assert run.calls == []


MISSING = [
    (DRILLS, []),
    (DRILLS, ["kill"]),
    (DRILLS, ["all"]),
    (DRILLS, ["-p"]),
    (DRILLS, ["-p", ""]),
    (DRILLS, ["-p", "", "kill"]),
    (SMOKE, []),
    (SMOKE, ["--keep"]),
    (SMOKE, ["-p"]),
    (SMOKE, ["-p", ""]),
]


@pytest.mark.parametrize(("script", "args"), MISSING, ids=_id)
def test_drill_scripts_refuse_missing_project(tmp_path: Path, script: str, args: list[str]) -> None:
    run = _run(tmp_path, script, args)

    _assert_refused(run)
    assert "-p" in run.stderr


@pytest.mark.parametrize("script", BOTH)
@pytest.mark.parametrize(
    "name",
    [
        "voxrelay",
        "voxrelay-",
        "VoxRelay-x",
        "voxrelay-X",
        "voxrelay_x",
        "demo-x",
        "other-x",
        "default",
        "-voxrelay-x",
        "voxrelay-x y",
        "voxrelay-x;touch-pwned",
        "voxrelay-x/../y",
        "voxrelay-x\n",
        "voxrelay-é",
        "voxrelay-x$(id)",
    ],
)
def test_drill_scripts_refuse_bad_name(tmp_path: Path, script: str, name: str) -> None:
    args = ["-p", name, "kill"] if script == DRILLS else ["-p", name]

    run = _run(tmp_path, script, args)

    _assert_refused(run)
    assert not (tmp_path / "pwned").exists()
    assert "voxrelay-" in run.stderr  # the message names the required pattern


@pytest.mark.parametrize("script", BOTH)
@pytest.mark.parametrize("tree_name", ["voxrelay-main", "VoxRelay-Main"])
def test_drill_scripts_refuse_default_project(tmp_path: Path, script: str, tree_name: str) -> None:
    args = ["-p", "voxrelay-main", "kill"] if script == DRILLS else ["-p", "voxrelay-main"]

    run = _run(tmp_path, script, args, tree_name=tree_name)

    _assert_refused(run)
    assert "default" in run.stderr.lower()


@pytest.mark.parametrize("script", BOTH)
@pytest.mark.parametrize(
    "projects",
    [["voxrelay-a", "voxrelay-b"], ["voxrelay-a", "voxrelay-a"], ["voxrelay-a", "voxrelay-main"]],
    ids=" ".join,
)
def test_drill_scripts_refuse_project_given_twice(
    tmp_path: Path, script: str, projects: list[str]
) -> None:
    args = ["-p", projects[0], "-p", projects[1]]
    args += ["kill"] if script == DRILLS else []

    run = _run(tmp_path, script, args)

    _assert_refused(run)


@pytest.mark.parametrize(
    ("script", "args"),
    [
        (DRILLS, ["-p", DRILL_PROJECT, "bogus"]),
        (DRILLS, ["-p", DRILL_PROJECT, "--keep"]),
        (SMOKE, ["-p", DRILL_PROJECT, "kill"]),
        (SMOKE, ["-p", DRILL_PROJECT, "--bogus"]),
        (SMOKE, ["-p", DRILL_PROJECT, "--keep", "--keep", "extra"]),
    ],
    ids=_id,
)
def test_drill_scripts_refuse_unknown_arguments(
    tmp_path: Path, script: str, args: list[str]
) -> None:
    run = _run(tmp_path, script, args)

    _assert_refused(run)


# --- the default project is never touched --------------------------------------------------


@pytest.mark.parametrize(("script", "args"), _invocations(), ids=_id)
@pytest.mark.parametrize("running", ["crm-mock", "api", "crm-mock,api"])
def test_drill_scripts_refuse_when_default_crm_running(
    tmp_path: Path, script: str, args: list[str], running: str
) -> None:
    run = _run(tmp_path, script, args, extra_env={"STUB_RUNNING": running})

    assert run.result.returncode not in (0, 126, 127), run.output
    assert "docker compose stop" in run.output
    assert run.compose_calls == []  # the pre-flight comes first: no compose call at all
    assert not any(call.argv[:1] in (("kill",), ("stop",), ("rm",)) for call in run.calls)
    assert any(call.argv[:1] in (("ps",), ("container",)) for call in run.calls), (
        "the pre-flight must look at the running containers with `docker ps`"
    )


@pytest.mark.parametrize(("script", "args"), _invocations()[:1] + _invocations()[-2:], ids=_id)
def test_preflight_names_the_down_command_of_another_demo_project(
    tmp_path: Path, script: str, args: list[str]
) -> None:
    run = _run(
        tmp_path,
        script,
        args,
        extra_env={"STUB_RUNNING": "crm-mock", "STUB_HOLDER": "voxrelay-cold"},
    )

    assert run.result.returncode not in (0, 126, 127), run.output
    assert "docker compose -p voxrelay-cold down -v" in run.stderr
    assert "docker compose stop" not in run.stderr  # that would stop nothing: wrong project
    assert run.compose_calls == []


def test_preflight_keeps_the_stop_hint_for_the_default_project(tmp_path: Path) -> None:
    run = _run(tmp_path, DRILLS, ["-p", DRILL_PROJECT, "kill"], extra_env={"STUB_RUNNING": "api"})

    assert "docker compose stop" in run.stderr
    assert "down -v" not in run.stderr


def test_preflight_keeps_the_stop_hint_for_a_holder_outside_the_demo_prefix(
    tmp_path: Path,
) -> None:
    run = _run(
        tmp_path,
        DRILLS,
        ["-p", DRILL_PROJECT, "kill"],
        extra_env={"STUB_RUNNING": "api", "STUB_HOLDER": "other-stack"},
    )

    assert "docker compose stop" in run.stderr
    assert "down -v" not in run.stderr


@pytest.mark.parametrize(("script", "args"), _invocations(), ids=_id)
def test_drill_scripts_run_past_preflight_when_default_is_down(
    full_run: _FullRuns, script: str, args: list[str]
) -> None:
    run = full_run(script, args)

    assert any(call.subcommand == "up" for call in run.compose_calls), run.output


# --- every compose call is scoped to the drill project and cut off from `.env` -------------


@pytest.mark.parametrize(("script", "args"), _invocations(), ids=_id)
def test_drill_scripts_every_compose_call_has_project_and_env_file(
    full_run: _FullRuns, script: str, args: list[str]
) -> None:
    run = full_run(script, args)

    assert run.compose_calls, run.output
    for call in run.compose_calls:
        assert call.project == DRILL_PROJECT, call.argv
        assert call.env_file is not None, call.argv
        assert call.env_file["exists"] is True, call.argv
        assert call.env_file["size"] == 0, call.argv  # an empty file: no real key reaches compose
        assert call.options_before_subcommand, call.argv
        assert DEFAULT_PROJECT not in call.argv


@pytest.mark.parametrize(("script", "args"), _invocations(), ids=_id)
def test_drill_scripts_never_pass_the_operators_keys_on(
    full_run: _FullRuns, script: str, args: list[str]
) -> None:
    run = full_run(script, args)

    assert run.compose_calls, run.output
    # `docker ps` and `docker kill` reach no container's environment; compose does.
    assert [call.argv for call in run.compose_calls if call.leaked_secrets] == []
    for value in SENTINEL_KEYS.values():
        assert value not in run.output


def test_drill_scripts_unset_the_operators_routing_variables(tmp_path: Path) -> None:
    ambient = {name: "operator-value" for name in docker_stub.AMBIENT_VARS}

    run = _run(tmp_path, DRILLS, ["-p", DRILL_PROJECT, "kill"], extra_env=ambient)

    assert run.compose_calls, run.output
    assert [(call.argv, call.ambient) for call in run.compose_calls if call.ambient] == []
    assert "operator-value" not in run.output


@pytest.mark.parametrize(("script", "args"), _invocations(), ids=_id)
def test_drill_scripts_start_from_down_v_on_their_own_project(
    full_run: _FullRuns, script: str, args: list[str]
) -> None:
    run = full_run(script, args)

    first = run.compose_calls[0]
    assert first.removes_volumes, first.argv
    assert first.project == DRILL_PROJECT
    removing = [call for call in run.calls if "-v" in call.argv or "--volumes" in call.argv]
    assert all(call.is_compose and call.project == DRILL_PROJECT for call in removing)
    assert not any(call.argv[:1] in (("rm",), ("system",), ("volume",)) for call in run.calls)


# --- the kill drill ------------------------------------------------------------------------


def test_kill_drill_times_out_without_a_running_job(full_run: _FullRuns) -> None:
    run = full_run(DRILLS, ["-p", DRILL_PROJECT, "kill"])

    assert run.result.returncode not in (0, 126, 127), run.output
    assert "timed out" in run.output.lower()
    assert any(call.subcommand == "up" for call in run.compose_calls)  # it did start the stack
    killed = [
        call
        for call in run.calls
        if call.argv[:1] == ("kill",) or call.subcommand in ("kill", "stop", "rm")
    ]
    assert killed == []  # nothing to kill: no container is touched


# --- static checks of the script text ------------------------------------------------------


def _drill_script_files() -> list[Path]:
    """drills.sh, smoke.sh and any new shell file next to them (a shared helper)."""
    found = {SCRIPTS_DIR / name for name in BOTH}
    missing = [path.name for path in found if not path.is_file()]
    assert not missing, f"scripts/{missing} do not exist yet"
    for path in SCRIPTS_DIR.rglob("*.sh"):
        if path.name not in EXISTING_SCRIPTS:
            found.add(path)
    return sorted(path for path in found if path.is_file())


def _logical_lines(path: Path) -> list[str]:
    """Non-comment lines with backslash continuations joined."""
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    return [line for line in text.splitlines() if not line.lstrip().startswith("#")]


COMPOSE_COMMAND = re.compile(r"(?:^|[;&|({]\s*|\$\(\s*|=\(\s*)\s*docker\s+compose\b")
PROJECT_FLAG = re.compile(r'-p\s+"?\$\{?PROJECT\}?"?')
ENV_FILE_FLAG = re.compile(r"--env-file[ =]")


def test_drill_scripts_static_every_docker_compose_has_project_and_env_file() -> None:
    files = _drill_script_files()
    assert {path.name for path in files} >= set(BOTH)

    for path in files:
        for line in _logical_lines(path):
            assert "docker-compose" not in line, f"{path.name}: use `docker compose`: {line}"
            if COMPOSE_COMMAND.search(line):
                assert PROJECT_FLAG.search(line), f'{path.name}: no -p "$PROJECT": {line}'
                assert ENV_FILE_FLAG.search(line), f"{path.name}: no --env-file: {line}"


def _wrappers(text: str) -> set[str]:
    """Names of functions or arrays that wrap `docker compose -p "$PROJECT" ...`."""
    flat = text.replace("\\\n", " ")
    functions = re.findall(r"(\w+)\s*\(\)\s*\{(.*?)(?:\n\s*\}|;\s*\})", flat, flags=re.DOTALL)
    arrays = re.findall(r"(\w+)=\((.*?)\)", flat, flags=re.DOTALL)
    return {
        name
        for name, body in [*functions, *arrays]
        if COMPOSE_COMMAND.search(body) and PROJECT_FLAG.search(body)
    }


def test_drill_scripts_static_no_down_v_without_project() -> None:
    files = _drill_script_files()
    wrappers = set().union(*(_wrappers(path.read_text(encoding="utf-8")) for path in files))
    for path in files:
        for line in _logical_lines(path):
            if not re.search(r"\bdown\b.*(\s-v\b|--volumes)", line):
                continue
            scoped = PROJECT_FLAG.search(line) or any(
                re.search(rf"\b{re.escape(name)}\b", line) for name in wrappers
            )
            assert scoped, f'{path.name}: `down -v` without -p "$PROJECT": {line}'


def test_drill_scripts_static_never_read_the_real_env_file() -> None:
    for path in _drill_script_files():
        for line in _logical_lines(path):
            for match in re.finditer(r"--env-file[ =]\s*(\S+)", line):
                target = match.group(1)
                assert "$" in target, f"{path.name}: --env-file must be the empty temp file"
                assert not re.search(r"(^|/)\.env\b", target), f"{path.name}: {line}"


def test_drill_scripts_static_no_blanket_docker_cleanup() -> None:
    for path in _drill_script_files():
        for line in _logical_lines(path):
            assert not re.search(r"\bdocker\s+(system|volume|network|image)\s", line), line
            assert not re.search(r"\bprune\b", line), line
            assert not re.search(r"\bdocker\s+(rm|stop)\b", line), line


def test_drill_scripts_static_secrets_never_echoed() -> None:
    sensitive = ("GROQ_API_KEY", "TRANSCRIPT_KEY")
    for path in _drill_script_files():
        for line in _logical_lines(path):
            if re.search(r"\b(echo|printf)\b", line):
                assert not any(f"${name}" in line or f"${{{name}" in line for name in sensitive)


def test_drill_scripts_static_every_select_is_scoped_to_the_tenant() -> None:
    for path in _drill_script_files():
        for line in _logical_lines(path):
            if "SELECT" in line and " FROM " in line:
                assert re.search(r"tenant_id = '[^']+'", line), (
                    f"{path.name}: a query without the tenant filter: {line.strip()[:80]}"
                )


def test_broken_key_drill_asserts_the_truncated_recording_outcome() -> None:
    lines = _logical_lines(SCRIPTS_DIR / DRILLS)
    start = next(i for i, line in enumerate(lines) if "drill_broken_key()" in line)
    end = next(
        i for i, line in enumerate(lines[start:], start) if "export STT_PROVIDER=fake" in line
    )
    body = "\n".join(lines[start:end])  # the first phase: before the fake-STT worker starts

    assert "$FAILED_OUTCOME" in body
    assert "0 requests" not in body


def test_drill_scripts_static_forbidden_name_is_documented() -> None:
    """The refusal rules are stated in the scripts so an operator can read them."""
    text = "\n".join(path.read_text(encoding="utf-8") for path in _drill_script_files())

    assert "^voxrelay-[a-z0-9-]+$" in text
    assert "docker compose stop" in text


def test_stub_log_is_valid_json_lines(tmp_path: Path) -> None:
    """Self-check of the fake: a call is logged with its argv and the env-file state."""
    docker_stub.install(tmp_path / "bin")
    log = tmp_path / "log"
    empty = tmp_path / "empty.env"
    empty.write_text("")
    env = {"STUB_LOG": str(log), "STUB_DEFAULT": "voxrelay-main", "STUB_RUNNING": "crm-mock,api"}

    subprocess.run(  # noqa: S603
        [str(tmp_path / "bin" / "docker"), "compose", "-p", "x", "--env-file", str(empty), "up"],
        env=env,
        check=True,
    )
    listed = subprocess.run(  # noqa: S603
        [str(tmp_path / "bin" / "docker"), "ps", "--format", "{{.Names}} {{.Ports}}"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    filtered = subprocess.run(  # noqa: S603
        [
            str(tmp_path / "bin" / "docker"),
            "ps",
            "--filter",
            "label=com.docker.compose.service=api",
            "-q",
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    (first, *_) = [json.loads(line) for line in log.read_text().splitlines()]
    assert first["env_file"] == {"path": str(empty), "exists": True, "size": 0}
    assert listed.stdout.splitlines() == [
        "voxrelay-main-crm-mock-1 127.0.0.1:8080->8080/tcp",
        "voxrelay-main-api-1 127.0.0.1:8000->8000/tcp",
    ]
    assert len(filtered.stdout.split()) == 1


def test_drill_scripts_derive_counts_from_the_sample_manifest() -> None:
    """No recording id or job count is pinned in the scripts except the one named constant."""
    common = (SCRIPTS_DIR / "drill-common.sh").read_text(encoding="utf-8")

    assert 'grep -o \'"recorded_at"\' "$SAMPLE_MANIFEST"' in common
    assert "TRUNCATED_ID=call_005" in common
    for path in _drill_script_files():
        text = "\n".join(_logical_lines(path))
        assert not re.search(r"\brec_\d{3}", text), path.name
        assert not re.search(r"=\s*(20|21)\b", text), path.name
        assert not re.search(r"\b(20|21) (jobs|done)", text), path.name
