"""Task 4.1: Turkish casefold (pure)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.text import tr_casefold


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("İSTANBUL", "istanbul"),
        ("IŞIK", "ışık"),
        ("IĞDIR", "ığdır"),
        ("ÇĞÖŞÜ", "çğöşü"),
        ("Zeynep", "zeynep"),
    ],
)
def test_tr_casefold_turkish_letters(text: str, expected: str) -> None:
    assert tr_casefold(text) == expected


@given(st.text())
def test_tr_casefold_preserves_length(text: str) -> None:
    assert len(tr_casefold(text)) == len(text)
