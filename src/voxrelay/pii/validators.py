"""Checksum validators, phone classification and the e-mail pattern (pure).

Digits are ASCII `[0-9]` only. Nothing here logs or puts a value in an exception message.
"""

import re
from enum import StrEnum
from typing import Final

_DIGITS_RE: Final = re.compile(r"[0-9]+")
_IBAN_RE: Final = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{1,30}")
_TCKN_LEN: Final = 11
_CARD_MIN: Final = 13
_CARD_MAX: Final = 19
_TR_IBAN_DIGITS: Final = 24
_PHONE_NATIONAL: Final = 10

# The written form: Unicode letters and digits, bounded quantifiers (a 100k-character token must
# not make the engine quadratic), a dot that may carry a space on one side (`gmail. com`, `gmail
# . com`). A spaced dot must not be followed by a capitalised word: that is the next sentence.
_EMAIL_LABEL = r"[^\W_][\w-]{0,62}"
_EMAIL_SEP = r"(?:\.|(?:\s\.\s?|\.\s)(?-i:(?![A-ZÇĞİÖŞÜ][a-zçğıöşüâîû])))"
EMAIL_RE: Final = re.compile(
    rf"[\w.%+-]{{1,64}}\s?@\s?{_EMAIL_LABEL}(?:{_EMAIL_SEP}{_EMAIL_LABEL}){{0,7}}"
    rf"{_EMAIL_SEP}[^\W\d_]{{2,24}}(?!\w)"
)


class PhoneKind(StrEnum):
    MOBILE = "mobile"
    LANDLINE = "landline"


def is_ascii_digits(value: str) -> bool:
    """True for a non-empty string made only of `0-9`."""
    return _DIGITS_RE.fullmatch(value) is not None


def tckn_valid(digits: str) -> bool:
    """Turkish national id: 11 digits, first not 0, both check digits right."""
    if len(digits) != _TCKN_LEN or not is_ascii_digits(digits) or digits[0] == "0":
        return False
    n = [int(char) for char in digits]
    tenth = (sum(n[0:9:2]) * 7 - sum(n[1:8:2])) % 10
    return n[9] == tenth and n[10] == sum(n[:10]) % 10


def luhn_valid(digits: str) -> bool:
    """Luhn checksum over any non-empty ASCII digit string."""
    if not is_ascii_digits(digits):
        return False
    total = 0
    for index, char in enumerate(reversed(digits)):
        digit = int(char)
        if index % 2 == 1:
            digit *= 2
            digit -= 9 if digit > 9 else 0  # noqa: PLR2004
        total += digit
    return total % 10 == 0


def card_valid(digits: str) -> bool:
    """13 to 19 digits that pass Luhn."""
    return _CARD_MIN <= len(digits) <= _CARD_MAX and luhn_valid(digits)


def iban_mod97_valid(iban: str) -> bool:
    """ISO 13616 shape (upper case, no spaces) and mod-97 remainder 1."""
    if _IBAN_RE.fullmatch(iban) is None:
        return False
    rearranged = iban[4:] + iban[:4]
    return int("".join(str(int(char, 36)) for char in rearranged)) % 97 == 1


def tr_iban_valid(digits_after_tr: str) -> bool:
    """The 24 digits after `TR` form a valid Turkish IBAN."""
    return (
        len(digits_after_tr) == _TR_IBAN_DIGITS
        and is_ascii_digits(digits_after_tr)
        and iban_mod97_valid("TR" + digits_after_tr)
    )


def phone_kind(digits: str) -> PhoneKind | None:
    """Classify a Turkish phone number given as bare digits, or None."""
    if not is_ascii_digits(digits):
        return None
    prefixed = True
    if len(digits) == _PHONE_NATIONAL + 1 and digits[0] == "0":
        national = digits[1:]
    elif len(digits) == _PHONE_NATIONAL + 2 and digits[:2] == "90":
        national = digits[2:]
    elif len(digits) == _PHONE_NATIONAL:
        national, prefixed = digits, False
    else:
        return None
    if national[0] == "5":
        return PhoneKind.MOBILE
    if prefixed and national[0] in "234":
        return PhoneKind.LANDLINE
    return None
