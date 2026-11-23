"""Booking dates and times in English speech, as protected spans (pure).

A call is a booking call: dates and times are the point of it and must reach the CRM. Every fuzzy
masking rule (the read-back join, plain context numbers, no-TLD e-mails, addresses, weak `I'm X`
names) is forbidden from emitting inside a protected span, and every window walk stops at one.
Checksum-validated numbers, literal `@` addresses and names the LLM gave are not fuzzy; they
ignore this module.

The expressions, written or spoken, found on the number-normalized copy and mapped back to raw
offsets (see `voxrelay.pii.lang.en.numbers`; `four thirty` is `4 30` there):

- clock times: `4:30`, `4.30`, `4 pm`, `4pm`, `4 p.m.`, `four o'clock`, `half past four`,
  `quarter to five`, `twenty past four`, `noon`, `midday`, `midnight`, `in the morning`,
  `four in the afternoon`. A spoken `two thirty` (`2 30`) or a bare hour only counts after an
  anchor (`at`, `by`, `around`, `from`, `until`, `before`, `after`, a weekday, `tomorrow`,
  `today`, `tonight`) or with `am`/`pm`/`o'clock`: alone it may be digits of a number;
- dates: weekdays (`next Tuesday`, `this Friday`, `Tuesday morning`), months, `March 5th`,
  `the 5th of March`, `5 March 2027`, `the fifth`, `5/3`, `03/05/2027` (US and UK order),
  `tomorrow`, `today`, `tonight`, `next week`, `this week`, `the day after tomorrow`. `May` is a
  modal verb far more often than a month: it counts only with a day or year (`May 5th`, `May
  2027`, `the 5th of May`) or after `in`, `of`, `since`, `until`, `by`, `early`, `late`, `mid`;
- ranges and lists (`between 2 and 4`, `2 to 4 pm`, `at two or three`, `Monday, Tuesday or
  Wednesday`) and durations (`in two days`, `a week from now`, `two weeks`).

There are two tiers, by shape. A span that starts with a word (`at 4`, `Tuesday`, `half past
four`) or a written clock (`4:30`) is anchored. A span that starts with a bare digit group (`4 pm`,
`7 in the morning`, `5 of May`, `2 to 4`) protects only when no digit group stands right before it
(across the separators of a dictated number, `, ` included): the last group of a dictated phone
(`... four seven, seven pm`) looks exactly like one and must stay part of the number. Either way, a
span that ends in a digit group must not have another digit group right after it (`at two one two
five five five ...` is a phone, not `at 2`), and `at 22` before a capitalised word is an address
(`at 22 Baker Street`), not a time.

A numeric date or duration that stands inside a longer run of digit groups is not a date (`555 03
05 2027` is a number), so those need a non-digit neighbour on both sides.

Neighbouring expressions separated by whitespace, a comma, a dash or a joining word (`and`, `or`,
`to`, `at`, `on`) are one span. Every regex is anchored at a word start or bounded (possessive
where a blank gap could backtrack) and the in-span checks bisect, so a long text costs about linear
time. Nothing is cached between calls (a transcript must not outlive its pass in
memory); a masking pass computes the spans once and hands them to every detector.
"""

import re
from bisect import bisect_right
from collections.abc import Iterable
from typing import Final

from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.model import Region
from voxrelay.pii.normalize import Normalized
from voxrelay.pii.text import en_casefold

_MONTHS_NOT_MAY: Final = (
    "january|february|march|april|june|july|august|september|october|november|december"
)
_WEEKDAY_LIST: Final = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
BOOKING_WORDS: Final[frozenset[str]] = frozenset(
    {
        *_MONTHS_NOT_MAY.split("|"),
        *_WEEKDAY_LIST.split("|"),
        *("today", "tomorrow", "tonight", "noon", "midday", "midnight", "lunchtime"),
        *("o'clock", "oclock"),
    }
)
BOOKING_PREFIXES: Final = ("appointment", "booking", "reservation")

_APOS = "['\u2019]"
_NLA = r"(?![^\W\d_])"  # no letter after
_WORD_START = r"(?<!\w)"
_NUMBER_START = r"(?<![\w.:/\-])"
_HOUR = r"(?:[01]?\d|2[0-3])"
_HOUR12 = r"(?:1[0-2]|0?[1-9])"
_MINUTE = r"[0-5]\d"
_DAY = r"(?:3[01]|[12]\d|0?[1-9])"
_YEAR = r"(?:19|20)\d{2}(?!\d)"
_YEAR_ANY = r"(?:19|20)\s?\d{2}(?!\d)"  # `2027`, or spoken `twenty twenty seven` (`20 27`)
_MONTH_ANY = rf"(?:{_MONTHS_NOT_MAY}|may)"
_WEEKDAY = rf"(?:{_WEEKDAY_LIST})"
_AMPM = rf"[ap]\.?m\.?{_NLA}"
_OCLOCK = rf"o{_APOS}?\s?clock{_NLA}"
_DAY_PART = r"(?:morning|afternoon|evening|night)"
_ORDINAL = (
    rf"(?:{_DAY}(?:st|nd|rd|th)|(?:(?:20|30)[\s-]?)?"
    r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth)"
    r"|tenth|eleventh|twelfth|(?:thir|four|fif|six|seven|eigh|nine)teenth|twentieth|thirtieth)"
    rf"{_NLA}"
)
_DAY_REF = rf"(?:{_ORDINAL}|{_DAY}(?!\d))"
_MINUTES = rf"(?:[:.]{_MINUTE}(?!\d)(?![.:]\d)|\s+{_MINUTE}(?!\d)|\s+0\s[1-9](?!\d))"
_CORE = rf"{_HOUR}(?!\d){_MINUTES}?"
_CORE12 = rf"{_HOUR12}(?!\d){_MINUTES}?"
_CLOCK = rf"{_CORE}(?:\s?{_AMPM}|\s*{_OCLOCK})?"
_LIST_SEP = r"(?:\s*,\s*(?:(?:or|and)\s+)?|\s+(?:or|and|to|till|until|through)\s+|\s*[-\u2013]\s*)"
_MAX_LIST = 12
_CLOCK_LIST = rf"{_CLOCK}(?:{_LIST_SEP}{_CLOCK}){{0,{_MAX_LIST}}}"
_CORE12_LIST = rf"{_CORE12}(?:{_LIST_SEP}{_CORE12}){{0,{_MAX_LIST}}}"
_ANCHOR = rf"(?:at|by|around|from|until|till|before|after|{_WEEKDAY}|tomorrow|today|tonight)"
_UNIT = r"(?:minute|hour|day|week|month)s?"
_DURATION_TAIL = r"(?:\s+(?:from\s+(?:now|today|tomorrow)|later))?"
_STANDALONE_END = (
    r"(?=\s*(?:[.,;!?]|\Z)|\s+(?:at|in|or|and|then|works|is|please|would|could)(?!\w))"
)

# Spans the at-rule finds: `at 4`, `Tuesday 4 15`, `from 2 to 4`. They also pass the address check.
_AT_RULE: Final = re.compile(
    rf"{_WORD_START}{_ANCHOR}\s+(?:(?:about|around|roughly|approximately)\s+)?{_CLOCK_LIST}"
)
_PATTERNS: Final = tuple(
    re.compile(pattern)
    for pattern in (
        # clock times
        rf"{_NUMBER_START}{_HOUR}[:.]{_MINUTE}(?!\d)(?![.:]\d)(?:\s?{_AMPM})?",
        rf"{_NUMBER_START}{_CORE12_LIST}\s?{_AMPM}",
        rf"{_NUMBER_START}{_CORE12_LIST}\s*{_OCLOCK}",
        rf"{_WORD_START}(?:half|(?:a\s+)?quarter)\s+(?:past|after|to|till|of)\s+{_HOUR12}(?!\d)"
        rf"(?:\s?{_AMPM})?",
        rf"{_NUMBER_START}(?:[1-5]\d|[1-9])(?!\d)(?:\s+minutes?)?\s+(?:past|after|to|till)\s+"
        rf"{_HOUR12}(?!\d)(?:\s?{_AMPM})?",
        rf"{_WORD_START}between\s+{_CLOCK}\s+and\s+{_CLOCK}",
        rf"{_WORD_START}(?:noon|midday|midnight|lunchtime|lunch\s+time){_NLA}",
        rf"{_WORD_START}(?:(?:in|during)\s+the|this|early|late)\s+(?:morning|afternoon|evening)"
        rf"{_NLA}|{_WORD_START}at\s+night{_NLA}",
        rf"{_NUMBER_START}{_CORE12}\s+(?:in\s+the\s+(?:morning|afternoon|evening)|at\s+night)"
        rf"{_NLA}",
        # weekdays and relative days
        rf"{_WORD_START}(?:(?:next|this|coming|last|on|every)\s+)?{_WEEKDAY}s?(?:{_APOS}s)?"
        rf"(?:\s+{_DAY_PART})?{_NLA}",
        rf"{_WORD_START}(?:(?:the\s+)?day\s+after\s+tomorrow|(?:the\s+)?week\s+after\s+next"
        rf"|tomorrow|today|tonight|(?:next|this|coming|the\s+following)\s+(?:week(?:end)?|month))"
        rf"(?:{_APOS}s)?(?:\s+{_DAY_PART})?{_NLA}",
        # months and days of the month
        rf"{_WORD_START}(?:(?:early|late|mid)[\s-]+)?(?:{_MONTHS_NOT_MAY})"
        rf"(?:\s+{_YEAR_ANY}|,?\s+(?:the\s+)?{_DAY_REF}(?:,?\s+{_YEAR_ANY})?)?{_NLA}",
        rf"{_WORD_START}may(?:\s+{_YEAR_ANY}|,?\s+(?:the\s+)?{_DAY_REF}(?:,?\s+{_YEAR_ANY})?)"
        rf"{_NLA}",
        rf"{_WORD_START}(?:in|of|since|until|till|by|during|through|early|late|mid|end\s+of"
        rf"|beginning\s+of)[\s-]+may{_NLA}",
        rf"{_NUMBER_START}(?:the\s+)?(?:{_ORDINAL}\s+(?:of\s+)?|{_DAY}(?!\d)\s+of\s+)"
        rf"{_MONTH_ANY}(?:,?\s+{_YEAR_ANY})?{_NLA}",
        rf"{_NUMBER_START}{_DAY}(?!\d)\s+(?:{_MONTHS_NOT_MAY})(?:,?\s+{_YEAR_ANY})?{_NLA}",
        rf"{_NUMBER_START}{_DAY}(?!\d)\s+may(?:,?\s+{_YEAR_ANY}"
        rf"|(?=\s*[.,;!?]|\s*\Z|\s+at(?!\w)))",
        rf"{_WORD_START}(?:on\s+)?the\s+{_ORDINAL}{_STANDALONE_END}",
        # durations without digits
        rf"{_WORD_START}(?:(?:in|within)\s+)?(?:a|an|a\s+couple\s+of|a\s+few|couple\s+of)\s+"
        rf"{_UNIT}{_NLA}{_DURATION_TAIL}",
    )
)
# Numeric dates and durations: only where no other digit group stands next to them.
_NUMERIC_DATES: Final = tuple(
    re.compile(pattern)
    for pattern in (
        rf"(?<![\d.:/\-]){_DAY}/{_DAY}(?:/(?:{_YEAR}|\d\d(?!\d)))?(?![\d/])",
        rf"(?<![\d.:/\-]){_DAY}([.-]){_DAY}\1(?:{_YEAR}|\d\d(?!\d))(?![.:]\d)",
        rf"(?<![\d.:/\-]){_DAY}\s+{_DAY}\s+{_YEAR}",
    )
)
# A number keyword right before a numeric date makes it the number (`sort code 20-01-15`).
_KEYWORD_BEFORE: Final = re.compile(
    r"(?<![^\W\d_])(?:sort\s+code|account|card|phone|number)(?:\s+(?:number|no\.?))?"
    r"(?:\s+(?:is|was))?\s*[:#]?\s*\Z"
)
_KEYWORD_WINDOW: Final = 32
_ISOLATED_PATTERNS: Final = tuple(
    re.compile(pattern)
    for pattern in (
        rf"{_NUMBER_START}(?:(?:in|within)\s+)?\d{{1,2}}(?:\s+(?:or|to)\s+\d{{1,2}}"
        rf"|\s*[-\u2013]\s*\d{{1,2}})?\s+(?:more\s+)?{_UNIT}{_NLA}{_DURATION_TAIL}",
    )
)
# Possessive: a long blank gap that is not a join fails in one pass, not one per split of it.
_JOINING_GAP: Final = re.compile(
    r"\s*+(?:,|[-\u2013]|(?:and|or|to|at|on|from|till|until|through|by|around)\s)?+\s*+"
)
_DIGIT_BEFORE: Final = re.compile(r"\d(?:[\s\-./()]{1,2}|,\s?)\Z")
# A digit group after the expression, unless it is the start of a clock time (`14:00`).
_DIGIT_AFTER: Final = re.compile(rf"(?:[\s\-./()]{{1,2}}|,\s?)\d(?!\d?[:.]{_MINUTE}(?!\d))")
_WRITTEN_CLOCK: Final = re.compile(r"\d{1,2}[:.]\d")
_WORD_AFTER: Final = re.compile(r"\s+([^\W\d_])([^\W\d_]?)")
_CALENDAR_RE: Final = re.compile(
    rf"(?:{_MONTHS_NOT_MAY}|may)(?:{_APOS}s)?|{_WEEKDAY}s?(?:{_APOS}s)?"
)
_POSSESSIVE_RE: Final = re.compile(rf"{_APOS}s\Z")
_EDGE: Final = ".,;:!?…()\"'"
_BEFORE_WINDOW: Final = 9


def is_booking_word(word: str) -> bool:
    """True for a calendar word (not `may`), `today`, `noon`, `o'clock` or `appointment...`."""
    base = _POSSESSIVE_RE.sub("", en_casefold(word).strip(_EDGE))
    return base in BOOKING_WORDS or base.startswith(BOOKING_PREFIXES)


def is_calendar_word(word: str) -> bool:
    """True for a month or weekday name alone (`May`, `june`, `Tuesday's`, `Fridays`)."""
    return _CALENDAR_RE.fullmatch(en_casefold(word)) is not None


class _Cover:
    """The positions inside any of some ranges, looked up by bisection (not one scan per query)."""

    def __init__(self, ranges: Iterable[tuple[int, int]]) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []
        for start, end in sorted(ranges):
            if self._ends and start <= self._ends[-1]:
                self._ends[-1] = max(self._ends[-1], end)
            else:
                self._starts.append(start)
                self._ends.append(end)

    def __contains__(self, position: int) -> bool:
        index = bisect_right(self._starts, position) - 1
        return index >= 0 and position < self._ends[index]


def _group_before(text: str, start: int, known: _Cover) -> bool:
    """A digit group of its own right before `start` (one inside a known span is not its own)."""
    before = text[max(0, start - _BEFORE_WINDOW) : start]
    behind = _DIGIT_BEFORE.search(before)
    return behind is not None and start - len(before) + behind.start() not in known


def _group_after(text: str, end: int, known: _Cover) -> bool:
    """A digit group of its own right after `end` (one inside a known span is not its own)."""
    ahead = _DIGIT_AFTER.match(text, end)
    return ahead is not None and ahead.end() - 1 not in known


def _isolated(text: str, start: int, end: int, known: _Cover) -> bool:
    """No digit group of its own right before or after `[start, end)`."""
    return not _group_before(text, start, known) and not _group_after(text, end, known)


def keyword_before(folded: str, start: int) -> bool:
    """A number keyword (`sort code`, `account`, `card`, `phone`, `number`) right before `start`."""
    before = folded[max(0, start - _KEYWORD_WINDOW) : start]
    return _KEYWORD_BEFORE.search(before) is not None


def _clear(folded: str, span: tuple[int, int], known: _Cover) -> bool:
    """The digit-group checks for a span: a bare digit start needs nothing before, a digit end
    nothing after (see the module docstring for the tiers)."""
    start, end = span
    bare = folded[start].isdigit() and _WRITTEN_CLOCK.match(folded, start) is None
    if bare and _group_before(folded, start, known):
        return False
    return not (folded[end - 1].isdigit() and _group_after(folded, end, known))


def _address_after(cased: str, end: int, known: _Cover) -> bool:
    """A capitalised word right after an at-rule hour (`at 22 Baker Street`), not `I` or a date."""
    word = _WORD_AFTER.match(cased, end)
    if word is None or not word.group(1).isupper() or word.start(1) in known:
        return False
    return not (word.group(1) == "I" and not word.group(2))


def _candidates(folded: str, cased: str) -> list[tuple[int, int]]:
    """Every pattern match; at-rule matches that read as an address are left out."""
    spans = [match.span() for pattern in _PATTERNS for match in pattern.finditer(folded)]
    at_rule = [match.span() for match in _AT_RULE.finditer(folded)]
    known = _Cover([*spans, *at_rule])
    return sorted([*spans, *(s for s in at_rule if not _address_after(cased, s[1], known))])


def _ranges(folded: str, cased: str) -> list[tuple[int, int]]:
    candidates = _candidates(folded, cased)
    merged = _Cover(_merged(folded, candidates))
    dates = [
        match.span()
        for pattern in _NUMERIC_DATES
        for match in pattern.finditer(folded)
        if not keyword_before(folded, match.start())
    ]
    durations = [
        match.span() for pattern in _ISOLATED_PATTERNS for match in pattern.finditer(folded)
    ]
    numeric = [span for span in [*dates, *durations] if _isolated(folded, *span, merged)]
    known = _Cover([*candidates, *numeric])
    kept = [span for span in candidates if _clear(folded, span, known)]
    return sorted([*kept, *numeric])


def _merged(folded: str, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Ranges that overlap, or have only whitespace, a comma, a dash or a joining word between,
    become one."""
    merged: list[tuple[int, int]] = []
    for start, end in ranges:
        if merged and (
            start <= merged[-1][1] or _JOINING_GAP.fullmatch(folded, merged[-1][1], start)
        ):
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def protected_ranges(normalized: Normalized) -> tuple[Region, ...]:
    """The protected ranges in the offsets of the normalized copy (what digit groups use).

    Nothing is cached: a transcript is never kept in memory beyond its own pass; callers compute
    the ranges once per pass and hand them down.
    """
    folded = en_casefold(normalized.text)
    ranges = _merged(folded, _ranges(folded, normalized.text))
    return tuple(Region(start, end) for start, end in ranges)


def raw_spans(normalized: Normalized, ranges: tuple[Region, ...]) -> tuple[Region, ...]:
    """`ranges` (offsets of the normalized copy) as spans of the raw text."""
    regions = []
    for region in ranges:
        raw_start, raw_end = normalized.to_raw(region.start, region.end)
        regions.append(Region(raw_start, raw_end))
    return tuple(regions)


def protected_spans(text: str, normalized: Normalized) -> tuple[Region, ...]:
    """Raw-offset spans of the booking dates and times in `text` (`normalized` is its copy)."""
    if normalized.raw != text:
        raise ValueError("normalized copy of another text: expected the same text")
    return raw_spans(normalized, protected_ranges(normalized))


def protected_in(text: str) -> tuple[Region, ...]:
    """`protected_spans` of `text` with its own normalized copy."""
    return protected_spans(text, normalize_numbers(text))
