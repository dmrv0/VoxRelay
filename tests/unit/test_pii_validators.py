"""Task 4.1: checksum validators, phone kinds and the e-mail pattern (pure, synthetic numbers)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.support import imported_roots
from voxrelay.pii import validators
from voxrelay.pii.lang.tr import validators as tr_validators
from voxrelay.pii.lang.tr.validators import PhoneKind, phone_kind, tckn_valid, tr_iban_valid
from voxrelay.pii.validators import (
    EMAIL_RE,
    card_valid,
    iban_mod97_valid,
    is_ascii_digits,
    luhn_valid,
)


def _arabic(digits: str) -> str:
    """The same digits written with Arabic-Indic numerals (U+0660..U+0669)."""
    return "".join(chr(0x660 + int(char)) for char in digits)


TCKN_OK = "10000000146"
TCKN_OK2 = "10000000078"
TCKN_NEG_INTERMEDIATE = "19090909018"  # odd*7 - even = -29
CARD_16 = "4111111111111111"
CARD_13 = "4222222222222"
CARD_19 = "4000000000000000006"
CARD_12 = "400000000002"
CARD_20 = "40000000000000000002"
IBAN_TR = "TR330006100519786457841326"
IBAN_TR_DIGITS = "330006100519786457841326"
IBAN_GB = "GB82WEST12345698765432"
ARABIC_TCKN = _arabic("10000000146")


PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}


def _make_tckn(first_nine: list[int]) -> str:
    odd = sum(first_nine[0::2])
    even = sum(first_nine[1::2])
    d10 = (odd * 7 - even) % 10
    d11 = (sum(first_nine) + d10) % 10
    return "".join(map(str, [*first_nine, d10, d11]))


def _luhn_check_digit(body: str) -> str:
    total = 0
    for index, char in enumerate(reversed(body)):
        digit = int(char)
        if index % 2 == 0:
            digit *= 2
            if digit > 9:  # noqa: PLR2004
                digit -= 9
        total += digit
    return str((10 - total % 10) % 10)


def _tr_iban_digits(bban: str) -> str:
    rearranged = int(bban + "292700")  # "TR" -> 29 27, check digits 00
    return f"{98 - rearranged % 97:02d}{bban}"


def _replace(value: str, index: int, digit: str) -> str:
    return value[:index] + digit + value[index + 1 :]


def test_is_ascii_digits() -> None:
    assert is_ascii_digits("0123456789")
    assert not is_ascii_digits("")
    assert not is_ascii_digits("12a")
    assert not is_ascii_digits(chr(0xFF11) + chr(0xFF12))
    assert not is_ascii_digits("١٢")


def test_tckn_valid_examples() -> None:
    assert tckn_valid(TCKN_OK)
    assert tckn_valid(TCKN_OK2)
    assert tckn_valid(TCKN_NEG_INTERMEDIATE)


@pytest.mark.parametrize(
    "value",
    [
        "10000000145",
        "10000000136",
        "00000000000",
        "01000000146",
        "1000000014",
        "100000001460",
        "1000000014a",
        chr(0xFF11) + "0000000146",
        "",
    ],
)
def test_tckn_near_misses(value: str) -> None:
    assert tckn_valid(value) is False


@given(
    st.integers(min_value=1, max_value=9),
    st.lists(st.integers(min_value=0, max_value=9), min_size=8, max_size=8),
    st.integers(min_value=0, max_value=10),
    st.integers(min_value=1, max_value=9),
)
def test_tckn_detects_every_single_digit_change(
    d1: int, rest: list[int], index: int, offset: int
) -> None:
    valid = _make_tckn([d1, *rest])
    assert tckn_valid(valid)
    other = str((int(valid[index]) + offset) % 10)

    assert tckn_valid(_replace(valid, index, other)) is False


def test_luhn_examples() -> None:
    for value in (CARD_16, CARD_13, CARD_19, CARD_12, CARD_20):
        assert luhn_valid(value) is True
    for value in ("4111111111111112", "4222222222223", "", "4111-1111"):
        assert luhn_valid(value) is False


def test_card_length_bounds() -> None:
    assert card_valid(CARD_13)
    assert card_valid(CARD_16)
    assert card_valid(CARD_19)
    assert card_valid(CARD_12) is False
    assert card_valid(CARD_20) is False
    assert card_valid("4111111111111112") is False


@given(
    st.lists(st.integers(min_value=0, max_value=9), min_size=11, max_size=18),
    st.integers(min_value=0, max_value=18),
    st.integers(min_value=1, max_value=9),
)
def test_luhn_detects_every_single_digit_change(body: list[int], index: int, offset: int) -> None:
    text = "".join(map(str, body))
    valid = text + _luhn_check_digit(text)
    assert luhn_valid(valid)
    position = index % len(valid)
    other = str((int(valid[position]) + offset) % 10)

    assert luhn_valid(_replace(valid, position, other)) is False


def test_iban_examples() -> None:
    assert iban_mod97_valid(IBAN_TR)
    assert iban_mod97_valid(IBAN_GB)
    assert tr_iban_valid(IBAN_TR_DIGITS)


def test_iban_near_misses() -> None:
    assert iban_mod97_valid("TR340006100519786457841326") is False
    assert iban_mod97_valid(IBAN_GB[:-1] + "3") is False
    assert iban_mod97_valid(IBAN_TR.lower()) is False
    assert iban_mod97_valid("TR33") is False
    assert tr_iban_valid(IBAN_TR_DIGITS[:-1]) is False
    assert tr_iban_valid(IBAN_TR_DIGITS + "0") is False
    spaced = "TR33 0006 1005 1978 6457 8413 26"
    assert iban_mod97_valid(spaced) is False
    assert tr_iban_valid("33 0006 1005 1978 6457 8413 26") is False


@given(
    st.text(alphabet="0123456789", min_size=22, max_size=22),
    st.integers(min_value=0, max_value=23),
    st.integers(min_value=1, max_value=9),
)
def test_iban_detects_every_single_digit_change(bban: str, index: int, offset: int) -> None:
    valid = _tr_iban_digits(bban)
    assert tr_iban_valid(valid)
    other = str((int(valid[index]) + offset) % 10)

    assert tr_iban_valid(_replace(valid, index, other)) is False


@pytest.mark.parametrize("value", ["05321234567", "5321234567", "905321234567"])
def test_phone_kinds_mobile(value: str) -> None:
    assert phone_kind(value) is PhoneKind.MOBILE


@pytest.mark.parametrize("value", ["02123456789", "902123456789"])
def test_phone_kinds_landline(value: str) -> None:
    assert phone_kind(value) is PhoneKind.LANDLINE


@pytest.mark.parametrize(
    "value",
    ["2123456789", "06321234567", "01234567890", "0532123456", "053212345678", "", "0532-123"],
)
def test_phone_kinds_none(value: str) -> None:
    assert phone_kind(value) is None


@pytest.mark.parametrize("text", ["zeynep.kaya@example.com", "a@b.co", "z @ example.com"])
def test_email_regex_matches(text: str) -> None:
    assert EMAIL_RE.search(text) is not None


@pytest.mark.parametrize("text", ["zeynep@example", "@example.com", "zeynep at example.com"])
def test_email_regex_rejects(text: str) -> None:
    assert EMAIL_RE.search(text) is None


def test_validators_reject_non_ascii_digits() -> None:
    assert tckn_valid(ARABIC_TCKN) is False
    assert luhn_valid(ARABIC_TCKN) is False
    assert card_valid(ARABIC_TCKN) is False
    assert iban_mod97_valid("TR" + _arabic("33") + _arabic("0") * 22) is False
    assert tr_iban_valid(_arabic("33") + _arabic("0") * 22) is False
    assert phone_kind(_arabic("05321234567")) is None
    assert is_ascii_digits(ARABIC_TCKN) is False


def test_validators_module_is_pure() -> None:
    assert not (imported_roots(validators) & PURE_FORBIDDEN)
    assert not (imported_roots(tr_validators) & PURE_FORBIDDEN)
