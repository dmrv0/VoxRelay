"""Task 6.3: the chaos run is opt-in (marker, default deselection) and has its one-line wrapper."""

import os
import tomllib

from tests.support import REPO_ROOT

SCRIPT = REPO_ROOT / "scripts" / "e2e_chaos.sh"
COMMAND = "docker compose run --rm tests pytest -m e2e_chaos --no-cov"


def _ini() -> dict[str, object]:
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        return dict(tomllib.load(handle)["tool"]["pytest"]["ini_options"])


def test_e2e_chaos_marker_is_registered_and_deselected_by_default() -> None:
    ini = _ini()
    addopts = ini["addopts"]
    options = addopts if isinstance(addopts, str) else list(addopts)  # type: ignore[call-overload]

    assert any(str(m).startswith("e2e_chaos:") for m in ini["markers"])  # type: ignore[attr-defined]
    assert isinstance(options, list)
    expression = options[options.index("-m") + 1]
    assert "not e2e_chaos" in expression
    assert "not local_stt" in expression


def test_e2e_chaos_script_is_a_one_line_wrapper() -> None:
    lines = [ln for ln in SCRIPT.read_text().splitlines() if ln.strip() and not ln.startswith("#")]

    assert os.access(SCRIPT, os.X_OK)
    assert lines[0] == "set -euo pipefail"
    assert len(lines) == 2  # noqa: PLR2004 - strict mode plus the single command
    assert COMMAND in lines[1]
