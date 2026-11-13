"""Task 3.2: `configure_logging` silences the free-text INFO lines of httpx and httpcore."""

import logging
from collections.abc import Iterator

import pytest

from voxrelay.logging import configure_logging

NAMES = ("httpx", "httpcore")


@pytest.fixture
def restored_levels() -> Iterator[None]:
    levels = {name: logging.getLogger(name).level for name in NAMES}
    yield
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


def test_httpx_loggers_quiet(restored_levels: None) -> None:
    for name in NAMES:
        logging.getLogger(name).setLevel(logging.DEBUG)

    configure_logging("DEBUG")

    for name in NAMES:
        assert logging.getLogger(name).level == logging.WARNING
