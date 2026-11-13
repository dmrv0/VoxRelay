"""Shared pytest fixtures: environment isolation and logging hygiene.

Markers (`db`) are registered in `pyproject.toml`.
"""

import logging
from collections.abc import Iterator

import pytest
from hypothesis import settings as hypothesis_settings

from tests.support import SETTINGS_ENV_VARS

# Task 4.1: no example database (the image's /app is read-only), repeatable runs, no deadline.
hypothesis_settings.register_profile(
    "demo", database=None, derandomize=True, deadline=None, max_examples=100
)
# Task 4.6: `pytest --hypothesis-profile=voxrelay-deep --hypothesis-seed=N` runs every property
# with a raised example count and a fresh seed (not part of `ci.sh`; the default stays repeatable).
hypothesis_settings.register_profile(
    "voxrelay-deep", database=None, derandomize=False, deadline=None, max_examples=2000
)
hypothesis_settings.load_profile("demo")


@pytest.fixture
def clean_settings_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Remove every variable `Settings` reads so a test controls its configuration fully."""
    for name in SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture(autouse=True)
def _no_groq_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let a real key exported in a developer's shell reach a test or a child process."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _restore_root_logger() -> Iterator[None]:
    """Undo `configure_logging()` side effects so tests cannot leak handlers into each other."""
    root = logging.getLogger()
    level = root.level
    before = list(root.handlers)
    yield
    for handler in root.handlers:
        if handler not in before:
            handler.close()
    root.handlers[:] = before
    root.setLevel(level)
