"""A card's expiry date right after an expiry word beats the booking protection (pure).

`expires 04/28`, `Exp. 4/2028`, `the expiry date is April 2028`, `expires in April twenty-eight`:
the temporal rules (`voxrelay.pii.lang.en.temporal`) read the month and year as a booking date and
protect it, but after `exp`, `expiry`, `expires`, `expiring`, `expired`, `expiration` or `valid
thru` it is a card detail. Narrowly: only a protected span that starts right after such a word
(`date`, `is`, `was`, `in`, `on`, `:` may stand between) and is nothing but a month and a year
(`04/28`, `4-2028`, `April 2028`, `April twenty twenty-eight`) is masked as a `NUMBER`; it stays
protected for the other rules, so nothing is joined across it. `expires on Tuesday at 4` and
`expires next week` stay bookings.

Every regex is anchored or bounded; nothing is cached.
"""

import re
from collections.abc import Sequence
from typing import Final

from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.model import Detector, PiiType, Ranged, Span
from voxrelay.pii.text import en_casefold

_CUE_WINDOW: Final = 48
_CUE_BEFORE_RE: Final = re.compile(
    r"(?<![^\W\d_])(?:exp(?:ir(?:y|es|ed|ing|ation))?|valid\s{1,3}(?:thru|through|until))"
    r"(?:\s{1,3}date)?(?:['\u2019]s)?(?:\s{1,3}(?:is|was))?(?:\s{1,3}(?:in|on))?"
    r"(?![^\W\d_])[\s:.,\-]{0,4}\Z"
)
_MONTH = (
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december"
    r"|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)"
)
_YEAR = r"(?:\d{2}|\d{4}|20 \d{2})"
_MONTH_YEAR_RE: Final = re.compile(
    rf"(?:0?[1-9]|1[0-2]) ?[/.\-] ?{_YEAR}|{_MONTH}\.?(?: of)?,? {_YEAR}"
)


def _month_year(text: str, region: Ranged) -> bool:
    """`text[region]` is only a month and a year, written or spoken."""
    norm = normalize_numbers(text[region.start : region.end]).text
    folded = " ".join(en_casefold(norm).split())
    return _MONTH_YEAR_RE.fullmatch(folded) is not None


def _after_cue(folded: str, start: int) -> bool:
    return _CUE_BEFORE_RE.search(folded, max(0, start - _CUE_WINDOW), start) is not None


def expiry_spans(text: str, folded: str, protected: Sequence[Ranged]) -> list[Span]:
    """The protected spans that are an expiry date, as `NUMBER`s; `folded` is `en_casefold(text)`.

    They stay protected for every other rule: no piece inside one, no join across one.
    """
    return [
        Span(region.start, region.end, PiiType.NUMBER, Detector.CONTEXT)
        for region in protected
        if _after_cue(folded, region.start) and _month_year(text, region)
    ]
