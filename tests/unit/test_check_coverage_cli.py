"""Task 1.2 (builder): the command-line wrapper of scripts/check_coverage.py."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

from tests.support import REPO_ROOT, read_repo_file

SCRIPT = REPO_ROOT / "scripts" / "check_coverage.py"
TENANCY = "src/voxrelay/db/tenancy.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_coverage_cli_under_test", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_report(path: Path, percent: float) -> Path:
    # Built from the script's own list, so a new strict module needs no edit here (the exact list
    # is pinned in test_check_coverage.py).
    strict = _load().STRICT_MODULES
    report = {"files": {module: {"summary": {"percent_covered": percent}} for module in strict}}
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_main_returns_zero_when_strict_modules_are_fully_covered(tmp_path: Path) -> None:
    report = _write_report(tmp_path / "coverage.json", 100.0)

    assert _load().main([str(report)]) == 0


def test_main_returns_one_and_names_the_module_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _write_report(tmp_path / "coverage.json", 98.0)

    assert _load().main([str(report)]) == 1

    assert TENANCY in capsys.readouterr().err


def test_main_reads_the_report_named_in_argv_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = _write_report(tmp_path / "coverage.json", 100.0)
    monkeypatch.setattr("sys.argv", ["check_coverage.py", str(report)])

    assert _load().main() == 0


def test_default_report_is_the_one_pytest_cov_writes() -> None:
    assert str(_load().DEFAULT_REPORT) == "/tmp/coverage.json"  # noqa: S108


def test_ci_script_says_so_when_it_skips_the_coverage_gate() -> None:
    text = read_repo_file("scripts/ci.sh")

    assert 'echo "coverage gate skipped (subset run)" >&2' in text
    assert text.find("check_coverage.py") < text.find("coverage gate skipped")
