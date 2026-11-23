"""The birth date after an explicit English cue (pure; offsets of the number-normalized copy).

Cues: `date of birth` (`date of birth's`), `birth date`, `birthdate`, `DOB` (`D O B`, `D.O.B.`)
and `born` (`I was born`, `born on`, `born in`, a bare `born`). They are explicit, so the date is
masked although it is a booking shape. The date is the first date run within ten words after the
cue, across a question, a sentence end and fillers (`date of birth please? Yes, it's the ...`):

- a run is a day, month and year in any order and form: digit groups of the normalized copy
  (`19 6 90` of `nineteen six ninety`, `1 9 0 6 1 9 9 0`, `03/05/1985`, a two-digit year), ordinals
  (`19th`, `nineteenth`), month names, with `the`, `of`, `slash`, `dash` and `,`, `/`, `-`
  between them, at most twelve parts; it never crosses a sentence end (`Mar.` is no end);
- a run counts if it has a digit group and a month or ordinal, two digit groups, or three digits
  (`1990`); one or two digits alone (`born in 85`) count only right after the cue (two words);
  without a digit group an ordinal and a month count (`the fifth of March`);
- a run with a digit group that does not count (`4:30`, `at 2 pm` far from the cue) ends the
  search, a booking word (`Tuesday`, `tomorrow`, `appointment`), `but`, `so`, `then`, `book`,
  `call`, `ring`, `visit`, `meeting` or `birthday` too: one date per cue, and a cue followed by a
  booking stays a booking (`I was born here, so March 5th works`). Past a sentence end only an
  answer's fillers (`yes`, `uh`, `sure`, `it's`, `that's`, `please`, ...) may come before the date
  (`What is your date of birth? Can we do 5 March?` is a booking), and the date there must
  have a year before the call's (`reference_year`): `1990`, `19 90`, three digit groups (`19 6
  90`) or a two-digit year over 31 (`June 19th, 90`); `date of birth? Okay, on 03/05/2027 at 10`
  and `... Okay, the 12th of April at quarter to five` are bookings. Right after the cue the year
  does not matter. A placeholder (`[NAME]`) ends the search as well.

A cue's search ends at the next cue, and each cue reads a bounded number of words, so a long text
costs linear time; nothing is cached.
"""

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Final

from voxrelay.pii.lang.en.temporal import is_booking_word

NLA: Final = r"(?![^\W\d_])"  # no letter after
LEAD: Final = r"(?<![^\W\d_])"  # no letter before
MONTHS: Final = (
    "january|february|march|april|may|june|july|august|september|october|november|december"
    "|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec"
)
ORDINAL: Final = (
    r"(?:(?:3[01]|[12]\d|0?[1-9])(?:st|nd|rd|th)|(?:(?:20|30)[\s-]?)?"
    r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)"
    r"|tenth|eleventh|twelfth|(?:thir|four|fif|six|seven|eigh|nine)teenth|twentieth|thirtieth)"
    rf"{NLA}"
)
_CUE_RE: Final = re.compile(
    rf"{LEAD}(?:date\s+of\s+birth(?:['\u2019]s)?|birth\s?date|d\.?\s?o\.?\s?b{NLA}\.?|born{NLA})"
)
_TOKEN_RE: Final = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*")
_NUMBER_RE: Final = re.compile(r"\d+")
_ORDINAL_RE: Final = re.compile(ORDINAL)
_MONTH_RE: Final = re.compile(rf"(?:{MONTHS})")
_SEPARATOR_RE: Final = re.compile(r"\s{0,3}(?:[,/\-]|\.(?P<dot>\s?))?\s{0,3}")
_BRACKET_RE: Final = re.compile(r"[\[\]]")
_END_RE: Final = re.compile(r"[.?!\u2026]")
_JOINERS: Final = frozenset({"the", "of", "slash", "dash"})
_STOPS: Final = frozenset(
    "but so then book booked call ring visit meeting meetings birthday birthdays".split()
)
# The words that may follow a sentence end before the date (`date of birth? Yes, it's ...`).
_FILLERS: Final = frozenset(
    "yes yeah yep yup sure ok okay right uh um er erm hmm mm well it it's its is that that's this "
    "mine my sorry please of course absolutely certainly thanks i i'm was born on in".split()
)
_MAX_GAP: Final = 10
_MAX_PARTS: Final = 12
_NEAR: Final = 2
_FEW_DIGITS: Final = 2
_YEAR_DIGITS: Final = 4
_MAX_DAY: Final = 31
_DAY_MONTH_YEAR: Final = 3
_CENTURIES: Final = frozenset({"19", "20"})


@dataclass(frozen=True)
class _Part:
    start: int
    end: int
    word: str = field(repr=False)
    before: str = field(repr=False)  # the text between the previous word (or the cue) and this
    number: bool = False  # a digit group
    month: bool = False  # a month name
    ordinal: bool = False  # `19th`, `nineteenth`

    @property
    def dated(self) -> bool:
        return self.ordinal or self.month

    def opens(self) -> bool:
        return self.number or self.dated or self.word == "the"

    def joins(self) -> bool:
        return self.number or self.dated or self.word in _JOINERS


def _part(folded: str, start: int, end: int, before: str) -> _Part:
    word = folded[start:end]
    return _Part(
        start,
        end,
        word,
        before,
        number=_NUMBER_RE.fullmatch(word) is not None,
        month=_MONTH_RE.fullmatch(word) is not None,
        ordinal=_ORDINAL_RE.fullmatch(word) is not None,
    )


@dataclass(frozen=True)
class _Words:
    """Every word of the folded text, read once per call."""

    folded: str = field(repr=False)
    parts: list[_Part]
    starts: list[int]

    @classmethod
    def of(cls, folded: str) -> "_Words":
        parts: list[_Part] = []
        position = 0
        for match in _TOKEN_RE.finditer(folded):
            parts.append(
                _part(folded, match.start(), match.end(), folded[position : match.start()])
            )
            position = match.end()
        return cls(folded, parts, [part.start for part in parts])

    def after(self, position: int, limit: int) -> Iterator[_Part]:
        """The words from `position` to `limit` (the rest of a word `position` is in first:
        `dob15`)."""
        index = bisect_right(self.starts, position)
        if index and self.parts[index - 1].end > position:
            yield _part(self.folded, position, self.parts[index - 1].end, "")
        elif index < len(self.parts) and self.starts[index] < limit:
            yield replace(self.parts[index], before=self.folded[position : self.starts[index]])
            index += 1
        while index < len(self.parts) and self.starts[index] < limit:
            yield self.parts[index]
            index += 1


def _joined(before: _Part, after: _Part) -> bool:
    """True if `after` continues the run that ends with `before` (no sentence end between)."""
    separator = _SEPARATOR_RE.fullmatch(after.before)
    if separator is None:
        return False
    dot = separator.group("dot")
    return not dot or before.month


def _run(first: _Part, parts: Iterator[_Part]) -> tuple[list[_Part], _Part | None]:
    """The run that starts at `first` (without trailing joiners) and the part after it."""
    run = [first]
    after = next(parts, None)
    while after is not None and len(run) < _MAX_PARTS and after.joins():
        if not _joined(run[-1], after):
            break
        run.append(after)
        after = next(parts, None)
    while len(run) > 1 and run[-1].word in _JOINERS:
        run.pop()
    return run, after


def _counts(run: list[_Part], gap: int) -> bool:
    """True if `run` is a date (see the module docstring); `gap` words lie before it."""
    numbers = [part.word for part in run if part.number]
    month = any(part.month for part in run)
    ordinal = any(part.ordinal for part in run)
    if not numbers:
        return ordinal and month
    few = len(numbers) == 1 and len(numbers[0]) <= _FEW_DIGITS
    return ordinal or month or not few or gap <= _NEAR


def _years(run: list[_Part]) -> Iterator[int]:
    """The years written in `run`: `2027`, and `20 27` of a spoken `twenty twenty-seven`."""
    numbers = [part.word for part in run if part.number]
    for word, after in pairwise([*numbers, ""]):
        if len(word) == _YEAR_DIGITS:
            yield int(word)
        elif word in _CENTURIES and len(after) == _FEW_DIGITS:
            yield int(word + after)


def _birth_year(run: list[_Part], reference_year: int | None) -> bool:
    """True if `run` holds a year before the call's (`reference_year`; any year when None): a
    written year (`1990`, `19 90`), three digit groups (`19 6 90`) or a two-digit year (`90`)."""
    years = list(_years(run))
    if years:
        return reference_year is None or all(year < reference_year for year in years)
    numbers = [part.word for part in run if part.number]
    short = any(len(word) == _FEW_DIGITS and int(word) > _MAX_DAY for word in numbers)
    return len(numbers) >= _DAY_MONTH_YEAR or short


def _stops(part: _Part, *, crossed: bool) -> bool:
    """True if the gap word `part` ends the search; past a sentence end only a filler goes on."""
    if crossed and part.word.replace("\u2019", "'") not in _FILLERS:
        return True
    return part.word in _STOPS or is_booking_word(part.word)


def _date_after(
    words: _Words, cue: tuple[int, int], reference_year: int | None
) -> tuple[int, int] | None:
    """The `(start, end)` of the date run after the cue that ends at `cue[0]` and before the next
    cue (at `cue[1]`), or None."""
    parts = words.after(*cue)
    part = next(parts, None)
    gap, crossed = 0, False
    while part is not None and gap <= _MAX_GAP and not _BRACKET_RE.search(part.before):
        crossed = crossed or _END_RE.search(part.before) is not None
        if not part.opens():
            if _stops(part, crossed=crossed):
                return None
            gap, part = gap + 1, next(parts, None)
            continue
        run, part = _run(part, parts)
        if _counts(run, gap) and (not crossed or _birth_year(run, reference_year)):
            return run[0].start, run[-1].end
        if any(item.number for item in run):
            return None
        gap += len(run)
    return None


def birth_ranges(folded: str, reference_year: int | None) -> list[tuple[int, int]]:
    """`(start, end)` of each birth date after an explicit cue in `folded` (casefolded copy)."""
    cues = list(_CUE_RE.finditer(folded))
    if not cues:
        return []
    words = _Words.of(folded)
    limits = [cue.start() for cue in cues[1:]] + [len(folded)]
    found: list[tuple[int, int]] = []
    for cue, limit in zip(cues, limits, strict=True):
        date = _date_after(words, (cue.end(), limit), reference_year)
        if date is not None:
            found.append(date)
    return found
