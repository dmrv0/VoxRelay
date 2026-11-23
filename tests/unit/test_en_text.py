"""English pack: the length-preserving English casefold (`voxrelay.pii.text.en_casefold`, pure)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.text import en_accent_fold, en_casefold


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("JOHN SMITH", "john smith"),
        ("Illinois", "illinois"),
        ("IT IS", "it is"),
        ("İstanbul", "istanbul"),
        ("ÇĞÖŞÜ", "çğöşü"),
        ("", ""),
    ],
)
def test_en_casefold_lowercases_with_a_dotted_plain_i(text: str, expected: str) -> None:
    assert en_casefold(text) == expected


def test_en_casefold_never_produces_a_dotless_i() -> None:
    assert "ı" not in en_casefold("I IN ILLINOIS")


@given(st.text())
def test_en_casefold_preserves_length(text: str) -> None:
    assert len(en_casefold(text)) == len(text)


@given(st.text(alphabet="İIıiẞßǅǈΣςﬀİ\u0345A Z"))
def test_en_casefold_preserves_length_over_odd_unicode(text: str) -> None:
    assert len(en_casefold(text)) == len(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("José García", "jose garcia"),
        ("ZOË", "zoe"),
        ("Nguyễn", "nguyen"),
        ("Øystein Łukasz", "oystein lukasz"),
        ("Đorđe", "dorde"),
        ("İstanbul", "istanbul"),
        ("José", "josé"),  # a combining mark written apart stays
        ("ß ǅ", "ß ǆ"),
        ("Smith", "smith"),
        ("", ""),
    ],
)
def test_en_accent_fold_maps_accented_letters_to_their_base(text: str, expected: str) -> None:
    assert en_accent_fold(text) == expected


def test_en_accent_fold_agrees_with_en_casefold_on_ascii() -> None:
    text = "".join(chr(code) for code in range(128))

    assert en_accent_fold(text) == en_casefold(text)


@given(st.text())
def test_en_accent_fold_preserves_length(text: str) -> None:
    assert len(en_accent_fold(text)) == len(text)


SURROGATES = range(0xD800, 0xE000)


def test_en_accent_fold_preserves_length_over_every_code_point() -> None:
    text = "".join(chr(code) for code in range(0x110000) if code not in SURROGATES)

    assert len(en_accent_fold(text)) == len(text)
