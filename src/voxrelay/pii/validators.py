"""Language-free checksum validators and the e-mail pattern (pure).

Digits are ASCII `[0-9]` only. Nothing here logs or puts a value in an exception message. The
Turkish ones (TCKN, TR IBAN, phone kinds) live in `voxrelay.pii.lang.tr.validators`.
"""

import re
from typing import Final

_DIGITS_RE: Final = re.compile(r"[0-9]+")
_IBAN_RE: Final = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{1,30}")
_CARD_MIN: Final = 13
_CARD_MAX: Final = 19

# The written form: Unicode letters and digits, bounded quantifiers (a 100k-character token must
# not make the engine quadratic), a dot that may carry a space on one side (`gmail. com`, `gmail
# . com`). A spaced dot must not be followed by a capitalised word: that is the next sentence.
_EMAIL_LABEL = r"[^\W_][\w-]{0,62}"
_EMAIL_SEP = r"(?:\.|(?:\s\.\s?|\.\s)(?-i:(?![A-ZÇĞİÖŞÜ][a-zçğıöşüâîû])))"
EMAIL_RE: Final = re.compile(
    rf"[\w.%+-]{{1,64}}\s?@\s?{_EMAIL_LABEL}(?:{_EMAIL_SEP}{_EMAIL_LABEL}){{0,7}}"
    rf"{_EMAIL_SEP}[^\W\d_]{{2,24}}(?!\w)"
)


def is_ascii_digits(value: str) -> bool:
    """True for a non-empty string made only of `0-9`."""
    return _DIGITS_RE.fullmatch(value) is not None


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
