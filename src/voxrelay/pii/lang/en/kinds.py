"""Keyword-anchored English PII that is not a phone, card or e-mail: NI numbers, postcodes,
birth dates, addresses.

Rules (pure; every span is in raw offsets, none carries a value). Booking dates and times are
never part of a code or an address: swallowing one is a defect, not "failing safe".

- `NINO`, `POSTCODE` (UK postcodes and US ZIP codes): `voxrelay.pii.lang.en.kinds_codes`.
- `DOB`: after `date of birth`, `DOB`, `birth date`, `born` (`I was born`) the first date within
  ten words (`voxrelay.pii.lang.en.kinds_birth`); these cues are explicit and win over
  protection. After `birthday` a date (up to two words later; never past `appointment...`,
  `booking...`, `reservation...`, `and`, `but`, `so` or `then`: one date per cue) counts only if it
  has a year before the year of the call (`reference_year`, passed in, never the clock; a
  two-digit year, only in a numeric date, is read as 19xx or 20xx, whichever is not after it):
  `my birthday is 5 March 1985` is a birth date, `my birthday is March 5th` and `birthday party on
  5 March 2027` (the call's year) are bookings. With no reference year every explicit year after
  `birthday` counts and a date without one does not.
- `ADDRESS`: `voxrelay.pii.lang.en.kinds_address`.

Spans never overlap `taken` (what the number and e-mail detectors own) or each other: every kind
is cut around them and each part is masked. Every regex is bounded or anchored at a word start,
so a long text costs linear time; nothing is cached.
"""

import re
from collections.abc import Sequence
from typing import Final

from voxrelay.pii.lang.en.kinds_address import address_spans
from voxrelay.pii.lang.en.kinds_birth import LEAD, MONTHS, NLA, ORDINAL, birth_ranges
from voxrelay.pii.lang.en.kinds_codes import code_spans, piece_spans
from voxrelay.pii.lang.en.kinds_index import Blockers
from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.temporal import protected_in
from voxrelay.pii.model import Detector, PiiType, Ranged, Span
from voxrelay.pii.normalize import Normalized
from voxrelay.pii.text import en_casefold

_MONTH = rf"(?:{MONTHS}){NLA}\.?"
_DAY_REF = rf"(?:{ORDINAL}|(?:3[01]|[12]\d|0?[1-9])(?!\d))"
# `1985`, spoken `nineteen eighty five` (`19 85`) or `twenty oh five` (`20 0 5`).
_YEAR = r"(?:(?:19|20)\s?\d{2}|(?:19|20)\s0\s\d)(?!\d)"
_NUMERIC = (
    r"\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{2,4}(?!\d)"
    rf"|\d\s?\d?\s+\d\s?\d?\s+{_YEAR}"  # `15 3 1985`, spoken `oh three oh five ...`
)
_DATE = (
    rf"(?:the\s+)?{_DAY_REF}\s+(?:of\s+)?{_MONTH}(?:,?\s+{_YEAR})?"
    rf"|{_MONTH},?\s+{_YEAR}"
    rf"|{_MONTH}\s+(?:the\s+)?{_DAY_REF}(?:,?\s+{_YEAR})?"
    rf"|{_NUMERIC}"
)
_GAP = (
    r"(?:[,:]?\s+(?!(?:appointment|booking|reservation)|(?:and|but|so|then)(?![^\W\d_]))"
    r"[^\s\d\[\]]*[^\s\d\[\].,;:!?…]){0,2}?\s*[,:\-]?\s*"
)
_BIRTHDAY_RE: Final = re.compile(rf"{LEAD}birthdays?(?:['\u2019]s)?{NLA}{_GAP}(?P<date>{_DATE})")
_FULL_YEAR_RE: Final = re.compile(rf"{_YEAR}\Z")
_SHORT_YEAR_RE: Final = re.compile(r"[./-]\s*(\d{2})\Z")
_SPACE_RE: Final = re.compile(r"\s+")
_SHORT_YEAR_DIGITS: Final = 2


def _date_year(date: str) -> str | None:
    """The year digits of a date (`1985`, `85` of `5/3/85`), or None if it has no year."""
    full = _FULL_YEAR_RE.search(date)
    if full is not None:
        return _SPACE_RE.sub("", full.group())
    short = _SHORT_YEAR_RE.search(date)
    return None if short is None else short.group(1)


def _birth_year(digits: str, reference_year: int | None) -> bool:
    """True if the year `digits` is before `reference_year` (any year when it is None)."""
    if reference_year is None:
        return True
    year = int(digits)
    if len(digits) == _SHORT_YEAR_DIGITS:
        year += 2000 if 2000 + year <= reference_year else 1900
    return year < reference_year


def _birthday_date(match: re.Match[str], reference_year: int | None) -> bool:
    """A date after `birthday` that has a year before the year of the call."""
    year = _date_year(match.group("date"))
    return year is not None and _birth_year(year, reference_year)


def _dob_ranges(folded: str, reference_year: int | None) -> list[tuple[int, int]]:
    found = birth_ranges(folded, reference_year)
    found += [
        match.span("date")
        for match in _BIRTHDAY_RE.finditer(folded)
        if _birthday_date(match, reference_year)
    ]
    return found


def _dob_spans(
    norm: Normalized, blockers: Sequence[Span], reference_year: int | None
) -> list[Span]:
    spans: list[Span] = []
    blocked = Blockers(blockers)
    for first, last in sorted(set(_dob_ranges(en_casefold(norm.text), reference_year))):
        start, end = norm.to_raw(first, last)
        found = piece_spans(
            norm.raw, (start, end), blocked.within(start, end), PiiType.DOB, Detector.CONTEXT
        )
        blocked.add(found)
        spans += found
    return spans


def kind_spans(
    text: str,
    taken: Sequence[Span],
    reference_year: int | None = None,
    protected: Sequence[Ranged] | None = None,
) -> tuple[Span, ...]:
    """NI number, postcode, birth date and address spans that do not overlap `taken`, sorted.

    `protected` are the booking spans of `voxrelay.pii.lang.en.temporal` (computed here if None).
    """
    guard = protected_in(text) if protected is None else protected
    norm = normalize_numbers(text)
    codes = code_spans(norm, taken, guard)
    dates = _dob_spans(norm, [*taken, *codes], reference_year)
    addresses = address_spans(norm, [*taken, *codes, *dates], guard)
    return tuple(sorted([*codes, *dates, *addresses]))
