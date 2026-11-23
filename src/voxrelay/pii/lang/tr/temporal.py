"""Booking dates and times in Turkish speech, as protected spans (pure).

A call is a booking call: dates and times are the point of it and must reach the CRM. Every fuzzy
masking rule (the read-back join, plain context numbers, no-TLD e-mails, addresses, the birthday
cue, bare plates, weak `ben X` names) is forbidden from emitting inside a protected span, and
every window walk (local part, address phrase, digit cluster) stops at one. Checksum-validated
numbers, literal `@` addresses, a birth date after `doğum tarih...` or `doğdum`, and names the
LLM gave are not fuzzy; they ignore this module.

The expressions, written or spoken, found on the number-normalized copy and mapped back to raw
offsets (see `voxrelay.pii.lang.tr.numbers`; `on dört` is `14` there):

- clock times: `14:30`, `14.30`, `saat 14`, `saat 14 buçuk`, `saat 14.30`, an hour with a time
  suffix (`14'te`, `14te`, `on dörtte`, `üç buçukta`), lists and ranges (`saat on, on bir ya da
  on iki`, `14.00, 15.00 ve 16.00`, `10-11 arası`). A suffix written apart (`14 e`, `10 da`) only
  counts after `saat` or a date, because `14 ya` can also be a pause in a dictated number;
- dates: `5 Kasım`, `15 Mart 2027`, `11.03.2027`, `11 3 2027`, day lists (`10, 11, 12 Kasım`), month
  and weekday names, `yarın`, `bugün`, `haftaya`, `bu hafta`, with any case suffix;
- short durations (`2 gün sonra`, `bir hafta`).

There are two tiers. Anchored spans (anything with `saat`, a date, a weekday, a relative day,
`HH:MM`, a list or range) block every fuzzy rule. A bare span, an hour with a time suffix and
nothing else (`12'de`, `on dörtte`), protects only when no digit group stands right before it
(across the separators of a dictated number, `, ` included): the last group of a valid number
(`0532 212 34 12'den`) looks exactly like one and must stay part of the number.

A numeric date or duration that stands inside a longer run of digit groups is not a date (`0532
18 03 2027` is a number), so those need a non-digit neighbour on both sides.

Neighbouring expressions separated by whitespace, a comma, a dash or `ve` are one span. Every regex
is anchored at a word start or bounded, so a long text costs linear time. Nothing is cached
between calls (a transcript must not outlive its pass in memory); a masking pass computes the spans
once and hands them to every detector.
"""

import re
from typing import Final

from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.model import Region
from voxrelay.pii.normalize import Normalized
from voxrelay.pii.text import tr_casefold

_MONTH_LIST: Final = "ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık"
_WEEKDAY_LIST: Final = "pazartesi|salı|çarşamba|perşembe|cumartesi|cuma|pazar"
BOOKING_WORDS: Final[frozenset[str]] = frozenset(
    {*_MONTH_LIST.split("|"), *_WEEKDAY_LIST.split("|"), "yarın", "bugün", "saat"}
)
BOOKING_PREFIXES: Final = ("randevu", "rezervasyon")

_APOS = "['\u2019]"
_NOT_LETTER_AFTER = r"(?![^\W\d_])"
_WORD_START = r"(?<![^\W\d_])"
_NUMBER_START = r"(?<![\w.:/\-])"
_HOUR = r"(?:[01]?\d|2[0-3])"
_MINUTE = r"[0-5]\d"
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_MONTH_NUMBER = r"(?:0?[1-9]|1[0-2])"
_YEAR = r"(?:19|20)\d{2}(?!\d)"
# What a month, weekday or `yarın` takes: a case suffix, with or without an apostrophe.
_CASE = rf"(?:{_APOS}?(?:[dt][ae]n?|[yn]?[aeıiuü]|[yn]?[ıiuü]n|n[ıiuü]n|ki))?"
_MONTH = rf"(?:{_MONTH_LIST}){_CASE}{_NOT_LETTER_AFTER}"
_WEEKDAY = rf"(?:{_WEEKDAY_LIST}){_CASE}{_NOT_LETTER_AFTER}"
# The locative, dative and ablative of an hour: `14'te`, `14te`, `14'e`, `14'ten`.
_TIME_SUFFIX = rf"(?:{_APOS}(?:[dt][ae]n?|[yn]?[ae])|[dt][ae]|y[ae]){_NOT_LETTER_AFTER}"
# `ya` is a suffix and the start of `ya da`: the second reading wins in a list.
_SPACED_SUFFIX = rf"\s+(?:[dt][ae]|[yn]?[ae]){_NOT_LETTER_AFTER}(?!\s+da{_NOT_LETTER_AFTER})"
_HALF = rf"\s+buçuk(?:{_APOS}?[dt][ae])?{_NOT_LETTER_AFTER}"
_HOUR_ITEM = rf"{_HOUR}(?!\d)(?:[:.]{_MINUTE}(?![\d]))?(?:{_HALF})?"
_AND = r"(?:ve|ya\s+da|veya|yahut)"
_LIST_SEP = rf"(?:\s*,\s*(?:{_AND}\s+)?|\s+(?:{_AND}|ile)\s+|\s*[-\u2013]\s*)"
_UNITS = r"(?:bir|iki|üç|dör[dt]|beş|altı|yedi|sekiz|dokuz)"
_ON_SUFFIX = rf"{_APOS}?(?:[dt][ae]n?|[yn]?[ae]){_NOT_LETTER_AFTER}"
_MAX_LIST = 12

_ITEM = rf"{_HOUR_ITEM}(?:{_TIME_SUFFIX}|{_SPACED_SUFFIX})?"
# Between hours: a list separator, or only whitespace (`saat 18 17 9 18`).
_ITEM_SEP = rf"(?:{_LIST_SEP}|\s+)"
_RELATIVE = r"(?:yarın|bugün|öbür\s+gün|haftaya)"

# Anchored spans: the word `saat`, a date, a weekday, a relative day, a clock time `HH:MM`, a list.
# They block every fuzzy rule.
_ANCHORED: Final = tuple(
    re.compile(pattern)
    for pattern in (
        # clock times
        rf"{_NUMBER_START}{_HOUR}[:.]{_MINUTE}(?::{_MINUTE})?(?!\d)(?![.:]\d)(?:{_TIME_SUFFIX})?",
        rf"{_WORD_START}saat(?:ler\w*|\s+olarak)?:?\s+{_ITEM}(?:{_ITEM_SEP}{_ITEM}){{0,{_MAX_LIST}}}",
        rf"{_NUMBER_START}{_HOUR_ITEM}(?:{_ITEM_SEP}{_HOUR_ITEM}){{1,{_MAX_LIST}}}\s+saat(?:ler\w*)",
        rf"{_WORD_START}saat\s+(?:on|yirmi){_ON_SUFFIX}",
        rf"{_NUMBER_START}{_HOUR}(?:[:.]{_MINUTE})?\s*(?:[-\u2013]|ile|ila)\s*{_HOUR}(?:[:.]{_MINUTE})?"
        rf"\s+ara(?:sı|sında|sına|dan){_NOT_LETTER_AFTER}",
        # dates
        rf"{_NUMBER_START}(?:{_DAY}{_LIST_SEP}){{0,{_MAX_LIST}}}{_DAY}\.?\s+{_MONTH}"
        rf"(?:\s+{_YEAR})?",
        rf"{_NUMBER_START}(?:{_DAY}\.?\s+{_MONTH}|{_WEEKDAY}|{_RELATIVE})"
        rf"(?:\s+gün[üu]?{_NOT_LETTER_AFTER})?\s+{_HOUR_ITEM}{_SPACED_SUFFIX}",
        rf"{_WORD_START}{_MONTH}(?:\s+{_YEAR})?",
        rf"{_WORD_START}{_WEEKDAY}(?:\s+gün[üu]?{_NOT_LETTER_AFTER})?",
        rf"{_WORD_START}(?:yarın|bugün|haftaya|öbür\s+gün|(?:bu|gelecek)\s+hafta){_CASE}"
        rf"{_NOT_LETTER_AFTER}",
    )
)
# Bare spans: an hour with a time suffix and nothing else (`12'de`, `on dörtte`). The last group
# of a dictated number looks exactly like one (`0532 212 34 12'den`), so a bare span only counts
# when no digit group stands right before it.
_BARE: Final = tuple(
    re.compile(pattern)
    for pattern in (
        rf"{_NUMBER_START}{_HOUR}(?![\d.:/])(?:{_TIME_SUFFIX}|{_HALF})",
        rf"{_NUMBER_START}{_UNITS}(?:{_APOS}?(?:[dt][ae]n?|[yn]?[ae])){_NOT_LETTER_AFTER}",
    )
)
# Numeric dates and durations: only where no other digit group stands next to them.
_ISOLATED_PATTERNS: Final = tuple(
    re.compile(pattern)
    for pattern in (
        rf"(?<![\d.:/\-]){_DAY}([./-]){_MONTH_NUMBER}\1(?:{_YEAR}|\d\d(?!\d))",
        rf"(?<![\d.:/\-]){_DAY}\s+{_MONTH_NUMBER}\s+{_YEAR}",
        rf"{_NUMBER_START}\d{{1,2}}\s+(?:gün|hafta|ay|dakika)(?:\s+(?:sonra|önce)){{0,1}}"
        rf"{_NOT_LETTER_AFTER}",
    )
)
_JOINING_GAP: Final = re.compile(r"\s*(?:,|[-\u2013]|(?:ve|ya\s+da|veya|yahut|ile)\s)?\s*")
_DIGIT_BEFORE: Final = re.compile(r"\d[\s./\-]{1,2}\Z")
# A digit group right before, across the separators of a dictated number (`34 `, `34, `).
_GROUP_BEFORE: Final = re.compile(r"\d(?:[\s\-./()]{1,2}|,\s?)\Z")
# ... unless that digit group is the end of a clock time (`14:30 11 3 2027`).
_CLOCK_BEFORE: Final = re.compile(rf"(?<![\d.:/\-]){_HOUR}[:.]{_MINUTE}[\s./\-]{{1,2}}\Z")
# A digit group after the expression, unless it is the start of a clock time (`14:00`).
_DIGIT_AFTER: Final = re.compile(rf"[\s./\-]{{1,2}}\d(?!\d?[:.]{_MINUTE}(?!\d))")
_CALENDAR_RE: Final = re.compile(rf"(?:{_MONTH_LIST}|{_WEEKDAY_LIST}){_CASE}")
_APOSTROPHE_RE: Final = re.compile(_APOS)
_EDGE: Final = ".,;:!?…()\"'"
_BEFORE_WINDOW: Final = 9


def is_booking_word(word: str) -> bool:
    """True for a calendar word, `yarın`, `bugün`, `saat` or a `randevu...` word (any case)."""
    base = _APOSTROPHE_RE.split(tr_casefold(word).strip(_EDGE), maxsplit=1)[0]
    return base in BOOKING_WORDS or base.startswith(BOOKING_PREFIXES)


def is_calendar_word(word: str) -> bool:
    """True for a month or weekday name alone, with a case suffix (`nisan`, `kasımda`, `Cuma`)."""
    return _CALENDAR_RE.fullmatch(tr_casefold(word)) is not None


def _inside(position: int, ranges: list[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in ranges)


def _isolated(text: str, start: int, end: int, known: list[tuple[int, int]]) -> bool:
    """No digit group of its own right before or after `[start, end)`.

    A neighbouring group that is itself a booking expression (`10.1.2027 on dörtte`: `on` is `10`
    here) or the end of a clock time (`14:30 11 3 2027`) is no such neighbour.
    """
    before = text[max(0, start - _BEFORE_WINDOW) : start]
    behind = _DIGIT_BEFORE.search(before)
    ahead = _DIGIT_AFTER.match(text, end)
    return (
        behind is None
        or _CLOCK_BEFORE.search(before) is not None
        or _inside(start - len(before) + behind.start(), known)
    ) and (ahead is None or _inside(ahead.end() - 1, known))


def _clear_before(text: str, start: int, known: list[tuple[int, int]]) -> bool:
    """No digit group of its own right before `start` (one inside a known span is not its own)."""
    before = text[max(0, start - _BEFORE_WINDOW) : start]
    behind = _GROUP_BEFORE.search(before)
    return behind is None or _inside(start - len(before) + behind.start(), known)


def _ranges(folded: str) -> list[tuple[int, int]]:
    anchored = [match.span() for pattern in _ANCHORED for match in pattern.finditer(folded)]
    bare = [match.span() for pattern in _BARE for match in pattern.finditer(folded)]
    known = _merged(folded, sorted([*anchored, *bare]))
    numeric = [
        match.span()
        for pattern in _ISOLATED_PATTERNS
        for match in pattern.finditer(folded)
        if _isolated(folded, match.start(), match.end(), known)
    ]
    known = _merged(folded, sorted([*anchored, *numeric]))
    kept = [span for span in bare if _clear_before(folded, span[0], known)]
    return sorted([*anchored, *numeric, *kept])


def _merged(folded: str, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Ranges that overlap, or have only whitespace, a comma, a dash or `ve` between, become one."""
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
    folded = tr_casefold(normalized.text)
    return tuple(Region(start, end) for start, end in _merged(folded, _ranges(folded)))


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
