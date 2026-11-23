"""`require_pack`: the steps' one refusal of a language no pack serves (pure)."""

import pytest

from voxrelay.pii.lang import LANGUAGE_UNSUPPORTED, LANGUAGE_UNSUPPORTED_MESSAGE
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.queue.errors import PermanentError
from voxrelay.steps.base import require_pack


@pytest.mark.parametrize(
    ("language", "pack"), [("tr", TURKISH), ("TR-tr", TURKISH), ("en-US", ENGLISH)]
)
def test_a_served_language_gets_its_pack(language: str, pack: object) -> None:
    assert require_pack(language) is pack


def test_an_unserved_language_is_permanent_without_value_or_cause() -> None:
    with pytest.raises(PermanentError) as excinfo:
        require_pack("xq-SECRETVALUE")

    error = excinfo.value
    assert (error.error.code, error.error.message) == (
        LANGUAGE_UNSUPPORTED,
        LANGUAGE_UNSUPPORTED_MESSAGE,
    )
    assert "SECRETVALUE" not in repr(error)
    assert error.__cause__ is None
    assert error.__context__ is None
