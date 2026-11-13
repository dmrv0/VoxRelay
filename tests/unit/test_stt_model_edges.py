"""Reviewer fix 5 (3.1): a rejected raw transcript leaves no exception chain behind."""

import traceback

import pytest

from voxrelay.stt.model import transcript_from_bytes

MARKER = "SENTETIKMARKERQX"


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(f'{{"text": "{MARKER}'.encode(), id="truncated-json-holding-text"),
        pytest.param(f'{{"v": 1, "text": "{MARKER}", "extra": 1}}'.encode(), id="extra-key"),
        pytest.param(f'{{"v": 2, "text": "{MARKER}"}}'.encode(), id="future-version"),
        pytest.param(b"\xff\xfe", id="not-utf8"),
        pytest.param(b"[]", id="not-an-object"),
    ],
)
def test_rejection_has_neither_cause_nor_context(data: bytes) -> None:
    with pytest.raises(ValueError) as excinfo:
        transcript_from_bytes(data)

    assert excinfo.value.__cause__ is None
    assert excinfo.value.__context__ is None
    assert MARKER not in "".join(traceback.format_exception(excinfo.value))
