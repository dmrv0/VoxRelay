"""English phone classification and the shapes of SSNs, UK NI numbers and postcodes (pure).

Digits are ASCII `[0-9]` only, letters ASCII only (a non-ASCII value is never folded into a valid
shape). Nothing here logs or puts a value in an exception message. Shared checksums (Luhn, cards,
IBAN mod-97) live in `voxrelay.pii.validators`.

Fictional ranges are still phones: NANP `555-01xx` and Ofcom's drama numbers (`07700 900xxx`)
are what test data and made-up calls use, so they must be masked like any real number.
"""

import re
from enum import StrEnum
from typing import Final

from voxrelay.pii.validators import is_ascii_digits

_NANP_LEN: Final = 10
_UK_NATIONAL_LEN: Final = 10  # digits after the trunk `0`, or after `44`
_UK_SHORT_LEN: Final = 9  # `01xxx xxxxx` areas and `0800 xxx xxx`
_SSN_LEN: Final = 9

# HMRC: neither prefix letter is D, F, I, Q, U or V, the second is not O, some pairs are never
# issued. `QQ` is HMRC's own documentation example (`QQ 12 34 56 C`), the one everybody dictates
# when testing: it is accepted (over-mask rather than leak).
_NINO_RE: Final = re.compile(r"[A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z][0-9]{6}[A-D]")
_NINO_DOCUMENTATION: Final = "QQ"
_NINO_NEVER: Final = frozenset({"BG", "GB", "NK", "KN", "TN", "NT", "ZZ"})
_NINO_SEPARATORS_RE: Final = re.compile(r"[\s\-]+")

# The six UK postcode shapes (A9 9AA, A99 9AA, A9A 9AA, AA9 9AA, AA99 9AA, AA9A 9AA) and the
# Girobank `GIR 0AA`; the space between outward and inward code is optional (at most two).
_POSTCODE_RE: Final = re.compile(
    r"(?:[A-Z](?:[0-9]{1,2}|[0-9][A-Z])|[A-Z]{2}(?:[0-9]{1,2}|[0-9][A-Z])|GIR)\s{0,2}[0-9][A-Z]{2}"
)


class EnPhoneKind(StrEnum):
    NANP = "nanp"
    UK_MOBILE = "uk_mobile"
    UK_LANDLINE = "uk_landline"
    UK_NON_GEOGRAPHIC = "uk_non_geographic"


def _nanp(digits: str) -> bool:
    """10 digits whose area code and exchange both start with 2 to 9."""
    return len(digits) == _NANP_LEN and digits[0] in "23456789" and digits[3] in "23456789"


def _uk_national(digits: str) -> str | None:
    """The national significant number of a UK number (`0...`, `44...`, `44 0...`), or None."""
    if digits.startswith("0"):
        return digits[1:]
    if digits.startswith("440"):
        return digits[3:]
    if digits.startswith("44"):
        return digits[2:]
    return None


def _uk_kind(national: str) -> EnPhoneKind | None:
    if len(national) == _UK_SHORT_LEN and national[0] in "18":
        return EnPhoneKind.UK_LANDLINE if national[0] == "1" else EnPhoneKind.UK_NON_GEOGRAPHIC
    if len(national) != _UK_NATIONAL_LEN:
        return None
    if national[0] == "7":
        return EnPhoneKind.UK_MOBILE
    if national[0] in "12":
        return EnPhoneKind.UK_LANDLINE
    if national[0] in "38":
        return EnPhoneKind.UK_NON_GEOGRAPHIC
    return None


def phone_kind_en(digits: str) -> EnPhoneKind | None:
    """Classify a US/Canadian (NANP) or UK phone number given as bare digits, or None.

    NANP: 10 digits, or 11 led by the country code `1`. UK: `0` then 10 digits starting 1, 2, 3,
    7 or 8 (9 digits for `01` short areas and `0800`), or the same after `44` (with or without the
    trunk `0`, as in `+44 (0)20 ...`).
    """
    if not is_ascii_digits(digits):
        return None
    if _nanp(digits) or (len(digits) == _NANP_LEN + 1 and digits[0] == "1" and _nanp(digits[1:])):
        return EnPhoneKind.NANP
    national = _uk_national(digits)
    return None if national is None else _uk_kind(national)


def ssn_valid(digits: str) -> bool:
    """US Social Security number shape (9 digits, `AAA-GG-SSSS` without the separators).

    The area is not 000, 666 or 9xx, the group not 00, the serial not 0000.
    """
    return (
        len(digits) == _SSN_LEN
        and is_ascii_digits(digits)
        and digits[:3] not in {"000", "666"}
        and digits[0] != "9"
        and digits[3:5] != "00"
        and digits[5:] != "0000"
    )


def nino_valid(text: str) -> bool:
    """UK National Insurance number (`QQ 12 34 56 C`), any case, spaces or dashes between parts.

    Two prefix letters (HMRC rules, `QQ` accepted), six digits, a suffix A to D.
    """
    if not text.isascii():
        return False
    compact = _NINO_SEPARATORS_RE.sub("", text).upper()
    prefix = compact[:2]
    if prefix == _NINO_DOCUMENTATION:
        compact = "AA" + compact[2:]
    elif prefix in _NINO_NEVER:
        return False
    return _NINO_RE.fullmatch(compact) is not None


def postcode_valid(text: str) -> bool:
    """A UK postcode shape (`SW1A 1AA`, `M1 1AE`, `B33 8TH`), any case."""
    return text.isascii() and _POSTCODE_RE.fullmatch(text.upper()) is not None
