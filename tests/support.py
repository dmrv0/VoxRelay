"""Constants and tiny builders shared by the unit and integration suites.

Everything here is synthetic: no real transcript text, names, numbers or keys.
"""

import ast
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "samples"
MANIFEST_PATH = SAMPLES_DIR / "manifest.json"

# Every environment variable voxrelay.config.Settings reads. Tests clear or set them explicitly so
# that the developer's (or the container's) real configuration never leaks into an assertion.
SETTINGS_ENV_VARS: tuple[str, ...] = (
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "APP_DB_PASSWORD",
    "API_DB_PASSWORD",
    "STT_PROVIDER",
    "GROQ_API_KEY",
    "STT_MODEL",
    "LOCAL_WHISPER_MODEL",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_NAME_MODEL",
    "TRANSCRIPT_KEY",
    "TRANSCRIPT_KEY_ID",
    "CRM_BASE_URL",
    "LOG_LEVEL",
)

# The tracked synthetic sample set (`scripts/make_samples.py` writes it): seven recordings of
# tenant `demo`, `call_005` truncated on purpose, `call_007` byte-identical to `call_001`.
SAMPLE_COUNT = 7
SAMPLE_TRUNCATED_ID = "call_005"
SAMPLE_TRUNCATED_BYTES = 2048
SAMPLE_DUPLICATE_IDS = ("call_001", "call_007")
SAMPLE_FIRST_RECORDED_AT = "2027-03-01T09:12:10+03:00"
SAMPLE_DUPLICATE_RECORDED_AT = "2027-03-03T12:04:50+03:00"

VOXRELAY_TENANT = {"id": "demo", "name": "VoxRelay Call Center"}
DEFAULT_RECORDED_AT = "2027-03-05T08:55:00+03:00"


def manifest_entry(
    rec_id: str = "call_001",
    *,
    tenant_id: str = "demo",
    file: str | None = None,
    recorded_at: str = DEFAULT_RECORDED_AT,
) -> dict[str, str]:
    """Return one valid synthetic manifest recording entry."""
    return {
        "id": rec_id,
        "tenant_id": tenant_id,
        "file": file if file is not None else f"recordings/{rec_id}.wav",
        "language": "tr",
        "channel": "phone",
        "recorded_at": recorded_at,
    }


def write_manifest(
    path: Path,
    recordings: Sequence[Mapping[str, Any]],
    tenants: Sequence[Mapping[str, str]] = (VOXRELAY_TENANT,),
) -> Path:
    """Write a manifest.json to `path` and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"tenants": list(tenants), "recordings": list(recordings)}),
        encoding="utf-8",
    )
    return path


def write_audio(path: Path, size: int = 4096, seed: int = 0) -> bytes:
    """Write deterministic synthetic bytes (not real audio) and return them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = b"RIFF" + bytes((seed + i) % 256 for i in range(size - 4))
    path.write_bytes(data)
    return data


def read_repo_file(relative: str) -> str:
    """Read a text file of the repository, failing with a clear message if it is missing."""
    path = REPO_ROOT / relative
    assert path.is_file(), f"{relative} does not exist yet"
    return path.read_text(encoding="utf-8")


def compose_services(text: str) -> dict[str, str]:
    """Split a compose file into {service name: raw block text} (indentation-based, no YAML lib)."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if re.match(r"^services:\s*(#.*)?$", line)]
    assert starts, "compose file has no top-level `services:`"
    services: dict[str, list[str]] = {}
    indent: int | None = None
    current: str | None = None
    for line in lines[starts[0] + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            if current is not None:
                services[current].append(line)
            continue
        width = len(line) - len(line.lstrip())
        if width == 0:
            break
        indent = width if indent is None else indent
        match = re.match(r"\s*([A-Za-z0-9_.-]+)\s*:", line)
        if width == indent and match:
            current = match.group(1)
            services[current] = [line]
        elif current is not None:
            services[current].append(line)
    return {name: "\n".join(block) for name, block in services.items()}


def flatten(block: str) -> str:
    """Collapse list/flow punctuation so `["python", "-m", "x"]` and `python -m x` compare equal."""
    return " ".join(re.sub(r"[\[\]\"',]", " ", block).split())


def imported_roots(module: ModuleType) -> set[str]:
    """Top-level package names a module's source imports (to prove a module is pure)."""
    source = Path(str(module.__file__)).read_text(encoding="utf-8")
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found
