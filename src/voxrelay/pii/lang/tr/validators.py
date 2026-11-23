"""Turkish checksum validators and phone classification (pure).

Digits are ASCII `[0-9]` only. Nothing here logs or puts a value in an exception message.
"""

from enum import StrEnum
from typing import Final

from voxrelay.pii.validators import iban_mod97_valid, is_ascii_digits

_TCKN_LEN: Final = 11
_TR_IBAN_DIGITS: Final = 24
_PHONE_NATIONAL: Final = 10


class PhoneKind(StrEnum):
    MOBILE = "mobile"
    LANDLINE = "landline"


def tckn_valid(digits: str) -> bool:
    """Turkish national id: 11 digits, first not 0, both check digits right."""
    if len(digits) != _TCKN_LEN or not is_ascii_digits(digits) or digits[0] == "0":
        return False
    n = [int(char) for char in digits]
    tenth = (sum(n[0:9:2]) * 7 - sum(n[1:8:2])) % 10
    return n[9] == tenth and n[10] == sum(n[:10]) % 10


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
