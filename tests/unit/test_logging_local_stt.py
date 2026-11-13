"""Task 3.2 (builder's additions): third-party free-text INFO lines are silenced as well.

`httpx` and `httpcore` are pinned by the tester's `test_logging_httpx.py`. The local provider adds
faster-whisper and `huggingface_hub`, whose own HTTP stack is `httpx2` / `httpcore2` (a dependency
of `huggingface-hub` 2.x): each logs free text (URLs, file names) that must not reach a log line.
"""

import logging
from collections.abc import Iterator

import pytest

from voxrelay.logging import configure_logging

NAMES = ("faster_whisper", "huggingface_hub", "httpx2", "httpcore2")


@pytest.fixture
def restored_levels() -> Iterator[None]:
    levels = {name: logging.getLogger(name).level for name in NAMES}
    yield
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


@pytest.mark.parametrize("name", NAMES)
def test_library_logger_is_quiet(restored_levels: None, name: str) -> None:
    logging.getLogger(name).setLevel(logging.DEBUG)

    configure_logging("DEBUG")

    assert logging.getLogger(name).level == logging.WARNING


def test_a_child_logger_inherits_the_quiet_level(restored_levels: None) -> None:
    configure_logging("DEBUG")

    assert not logging.getLogger("huggingface_hub.file_download").isEnabledFor(logging.INFO)
