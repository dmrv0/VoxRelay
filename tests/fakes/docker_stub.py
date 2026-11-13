"""Task 8.1: a stand-in `docker` executable for the drill-script safety tests.

`install(directory, ...)` writes an executable `docker` into `directory` (put it first on `PATH`).
It never runs a container: every call is appended, as one JSON line, to the log file; it prints
nothing and exits 0, except that `docker ps` / `docker container ls` (and `docker compose ... ps`
for the default project) report the default project's containers named in `STUB_RUNNING`
(`crm-mock`, `api`, comma-separated; they belong to project `STUB_HOLDER` if set, else to the
default project), honouring `--filter` and `--format` the way the real CLI
does for the fields a safety check would use. The log records, per call, the argv, whether the
operator's secrets were present in the environment, and the size of the `--env-file` at call time.

The log also records which of `AMBIENT_VARS` were set.

Environment read by the stub: `STUB_LOG` (path), `STUB_DEFAULT` (the default compose project
name), `STUB_RUNNING`, `STUB_HOLDER` (optional, see above).
"""

import json
import stat
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

SECRET_VARS = ("GROQ_API_KEY", "TRANSCRIPT_KEY")
# Operator variables that would steer or leak into a compose call (a profile, a CRM address, a
# project or file override, a credential); a drill must remove every one before its first call.
AMBIENT_VARS = (
    "COMPOSE_PROFILES",
    "CRM_BASE_URL",
    "COMPOSE_PROJECT_NAME",
    "COMPOSE_FILE",
    "TRANSCRIPT_KEY_ID",
    "POSTGRES_PASSWORD",
    "APP_DB_PASSWORD",
    "API_DB_PASSWORD",
)
_VALUE_OPTIONS = frozenset(
    {
        "-p",
        "--project-name",
        "--env-file",
        "-f",
        "--file",
        "--profile",
        "--project-directory",
        "--ansi",
        "--progress",
    }
)

_STUB_SOURCE = """#!{python}
import json
import os
import re
import sys

SECRET_VARS = {secrets!r}
AMBIENT_VARS = {ambient!r}
PORTS = {{"crm-mock": "127.0.0.1:8080->8080/tcp", "api": "127.0.0.1:8000->8000/tcp"}}
PROJECT_LABEL = "com.docker.compose.project"
SERVICE_LABEL = "com.docker.compose.service"


def option_value(argv, names):
    for index, arg in enumerate(argv):
        if arg in names and index + 1 < len(argv):
            return argv[index + 1]
        for name in names:
            if arg.startswith(name + "=") and name.startswith("--"):
                return arg.split("=", 1)[1]
    return None


def env_file_state(argv):
    path = option_value(argv, ("--env-file",))
    if path is None:
        return None
    try:
        return {{"path": path, "exists": True, "size": os.stat(path).st_size}}
    except OSError:
        return {{"path": path, "exists": False, "size": None}}


def records():
    default = os.environ.get("STUB_HOLDER") or os.environ.get("STUB_DEFAULT", "")
    wanted = [x for x in os.environ.get("STUB_RUNNING", "").split(",") if x]
    return [
        {{
            "id": name.encode().hex()[:12].ljust(12, "0"),
            "name": default + "-" + name + "-1",
            "ports": PORTS[name],
            "labels": {{PROJECT_LABEL: default, SERVICE_LABEL: name}},
        }}
        for name in wanted
    ]


def keeps(record, filters):
    for flt in filters:
        key, _, value = flt.partition("=")
        if key == "label":
            name, _, wanted = value.partition("=")
            if name not in record["labels"]:
                return False
            if wanted and record["labels"][name] != wanted:
                return False
        elif key == "name" and re.search(value, record["name"]) is None:
            return False
        elif key == "publish" and ":" + value + "->" not in record["ports"]:
            return False
        elif key == "expose" and "->" + value + "/" not in record["ports"]:
            return False
    return True


def render(template, record):
    out = template.replace("{{{{.Names}}}}", record["name"])
    out = out.replace("{{{{.ID}}}}", record["id"])
    out = out.replace("{{{{.Ports}}}}", record["ports"])
    out = out.replace("{{{{.Status}}}}", "Up 1 minute")
    out = out.replace("{{{{.Image}}}}", "image")
    labels = ",".join(k + "=" + v for k, v in record["labels"].items())
    out = out.replace("{{{{.Labels}}}}", labels)
    return re.sub(
        r"\\{{\\{{\\s*\\.Label\\s+\\"([^\\"]+)\\"\\s*\\}}\\}}",
        lambda m: record["labels"].get(m.group(1), ""),
        out,
    )


def listing(argv):
    filters = []
    fmt = None
    quiet = False
    for index, arg in enumerate(argv):
        if arg in ("--filter", "-f") and index + 1 < len(argv):
            filters.append(argv[index + 1])
        elif arg.startswith("--filter="):
            filters.append(arg.split("=", 1)[1])
        elif arg == "--format" and index + 1 < len(argv):
            fmt = argv[index + 1]
        elif arg.startswith("--format="):
            fmt = arg.split("=", 1)[1]
        elif arg in ("-q", "--quiet"):
            quiet = True
    for record in records():
        if not keeps(record, filters):
            continue
        if quiet:
            print(record["id"])
        elif fmt is not None:
            print(render(fmt.replace("table ", ""), record))
        else:
            print(record["id"], "image", "Up", record["ports"], record["name"])


def is_listing(argv):
    if argv[:1] in (["ps"],) or argv[:2] in (["container", "ls"], ["container", "ps"]):
        return True
    if argv[:1] == ["compose"]:
        project = option_value(argv, ("-p", "--project-name"))
        return "ps" in argv[1:] and project == os.environ.get("STUB_DEFAULT")
    return False


def main():
    argv = sys.argv[1:]
    entry = {{
        "argv": argv,
        "secrets": {{name: bool(os.environ.get(name)) for name in SECRET_VARS}},
        "ambient": [name for name in AMBIENT_VARS if os.environ.get(name)],
        "env_file": env_file_state(argv),
    }}
    with open(os.environ["STUB_LOG"], "a", encoding="utf-8") as log:
        log.write(json.dumps(entry) + "\\n")
    if is_listing(argv):
        listing(argv)


main()
"""


@dataclass(frozen=True)
class Call:
    """One recorded `docker` invocation."""

    argv: tuple[str, ...]
    leaked_secrets: tuple[str, ...]
    ambient: tuple[str, ...]
    env_file: Mapping[str, object] | None

    @property
    def is_compose(self) -> bool:
        return self.argv[:1] == ("compose",)

    @property
    def project(self) -> str | None:
        return _value_of(self.argv, ("-p", "--project-name"))

    @property
    def env_file_path(self) -> str | None:
        return _value_of(self.argv, ("--env-file",))

    @property
    def subcommand(self) -> str | None:
        """The compose subcommand (`up`, `down`, `exec` ...): the first non-option word."""
        skip = False
        for arg in self.argv[1:]:
            if skip:
                skip = False
            elif arg in _VALUE_OPTIONS:
                skip = True
            elif not arg.startswith("-"):
                return arg
        return None

    def index(self, word: str) -> int:
        """Position of `word` in the argv (`-p` / `--env-file`), or -1."""
        return self.argv.index(word) if word in self.argv else -1

    @property
    def options_before_subcommand(self) -> bool:
        """`-p` and `--env-file` are compose global options: they must precede the subcommand."""
        sub = self.subcommand
        if sub is None:
            return False
        sub_at = self.argv.index(sub, 1)
        project_at = max(self.index("-p"), self.index("--project-name"))
        return 0 <= project_at < sub_at and 0 <= self.index("--env-file") < sub_at

    @property
    def removes_volumes(self) -> bool:
        return self.subcommand == "down" and bool({"-v", "--volumes"} & set(self.argv))


def _value_of(argv: Sequence[str], names: Sequence[str]) -> str | None:
    for index, arg in enumerate(argv[:-1]):
        if arg in names:
            return argv[index + 1]
    for arg in argv:
        for name in names:
            if name.startswith("--") and arg.startswith(name + "="):
                return arg.split("=", 1)[1]
    return None


def install(directory: Path) -> Path:
    """Write the executable stub `directory/docker` and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "docker"
    path.write_text(
        _STUB_SOURCE.format(python=sys.executable, secrets=SECRET_VARS, ambient=AMBIENT_VARS),
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def read_calls(log: Path) -> list[Call]:
    """Every call the stub logged, oldest first (empty if it was never called)."""
    if not log.exists():
        return []
    calls: list[Call] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        leaked = tuple(name for name, present in raw["secrets"].items() if present)
        ambient = tuple(raw["ambient"])
        calls.append(Call(tuple(raw["argv"]), leaked, ambient, raw["env_file"]))
    return calls
