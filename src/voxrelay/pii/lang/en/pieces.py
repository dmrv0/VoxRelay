"""Digit pieces the English context rule may use, with the shapes that are never PII taken out.

The validators and the context rule work on the digit groups of the detection copy (see
`voxrelay.pii.lang.en.numbers` and `voxrelay.pii.lang.en.detect`). This module turns the stretches
no validator claimed into `Piece`s in raw offsets and drops what is a booking or a price rather
than a number:

- clock times (`14:30`, `4.15`) and numeric dates (`05/03/2027`, `5-3-27`, `3 5 2027`, year
  first `2027 03 05`, `2027-03-05`) with a real day and month (`20-00-00` is a sort code, not a
  date), unless a number keyword stands right before the date (`sort code 20-01-15`, `account
  number 20/01/2027`; see `voxrelay.pii.lang.en.temporal.keyword_before`);
- the day numbers right before a month name (`5, 6 and 7 March`; `may` is not a month here, it is
  far more often a verb);
- an amount: the groups before a currency word (`dollars`, `pounds`, `bucks`, `cents`, `pence`,
  `quid`, a glued `p`, ...) or after `$`, `£`, `€` (`$1,250`, `1,250.00 dollars`). Only the amount
  itself goes (its thousands groups and decimals); a number before it in the same stretch stays.

English digits are dictated one word at a time (`two one two` is `2 1 2` in the copy), so a piece
is what is said between two pauses: groups with only whitespace or a hyphen between them are one
piece (`one two three, four five` is `123` and `45`), a comma, a period, a slash, a bracket or a
word ends it.

It also finds the digits of a number that someone dictated with read-back words in between
(`two one two, got it, five five five, got it, oh one four seven`): `validated_paths` walks the
pieces across short gaps (`got it`, `okay`, `yes`, `right`, `uh-huh`, `mm-hm`, `and`, `then`, any
three short words), skipping a piece that is only a spoken word (`one` of `one moment`) or a
repeat of the group before it (`two one two. Two one two, got it.`), and keeps a path only if its
digits are a valid number. Nothing else is ever joined across words. The caller bounds a walk:
which pieces may be in it (`shape`), how many (`limit`), and the protected booking spans it may
never cross (`stops`, see `voxrelay.pii.lang.en.temporal`).

Pieces inside a protected span are not pieces: a booking time is never digits for a context rule.
Every regex is bounded or anchored; nothing is cached.
"""

import re
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Final

from voxrelay.pii.lang.en.detect import DigitRun, RangeIndex, digit_groups
from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.temporal import keyword_before
from voxrelay.pii.model import Ranged, Span, cut_around

_TIME_RE: Final = re.compile(r"(?<![\d.:])(?:[01]?\d|2[0-3])[.:][0-5]\d(?!\d)(?![.:]\d)")
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_DATE_RE: Final = re.compile(
    rf"{_DAY}(?P<sep>[./-]){_DAY}(?P=sep)(?:\d{{2}}|\d{{4}})"
    rf"|{_DAY} {_DAY} (?:19|20)\d{{2}}"
    rf"|(?:19|20)\d{{2}}(?P<iso>[ ./-])(?:0?[1-9]|1[0-2])(?P=iso){_DAY}"
)
_MONTHS: Final = (
    "january|february|march|april|june|july|august|september|october|november|december"
    "|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_MONTH_AFTER_RE: Final = re.compile(rf"(?:st|nd|rd|th)?,?\s{{0,2}}(?:of\s+)?(?:{_MONTHS})\b")
_CURRENCY_AFTER_RE: Final = re.compile(
    r"(?:\s{0,2}(?:dollars?|bucks?|cents?|pounds?|pence|quid|euros?|usd|gbp|eur)|p)(?![^\W\d_])"
)
_CURRENCY_BEFORE_RE: Final = re.compile(r"[$£€]\s?\Z")
_MERGE_RE: Final = re.compile(r"[\s\-\u2010-\u2013]{1,3}")
_THOUSANDS: Final = 3
_DECIMALS: Final = 2
_MAX_DAY: Final = 31
_MAX_GAP_WORDS: Final = 3
_MAX_GAP_WORD_CHARS: Final = 12
_MAX_PATH_PIECES: Final = 12
_MAX_PATH_SKIPS: Final = 6
_MAX_PATH_DIGITS: Final = 24


@dataclass(frozen=True)
class Piece:
    """One digit piece in raw offsets; the digits never show in the repr."""

    start: int
    end: int
    digits: str = field(repr=False)


def stretch_groups(text: str, start: int, end: int) -> list[Piece]:
    """The digit groups of `text[start:end]`, one `Piece` each, in raw offsets."""
    norm = normalize_numbers(text[start:end])
    found: list[Piece] = []
    for group in digit_groups(norm.text):
        first, last = norm.to_raw(group.start, group.end)
        found.append(Piece(start + first, start + last, group.digits))
    return found


def _amount_after(text: str, groups: Sequence[Piece]) -> int:
    """How many groups at the end of `groups` are an amount before a currency word (0 if none)."""
    if _CURRENCY_AFTER_RE.match(text, groups[-1].end) is None:
        return 0
    count = 1
    if len(groups) > 1 and _gap(text, groups[-2], groups[-1]) == ".":
        count += 1 if len(groups[-1].digits) <= _DECIMALS else 0
    while count < len(groups) and _thousands(text, groups[-count - 1], groups[-count]):
        count += 1
    return count


def _amount_before(text: str, groups: Sequence[Piece]) -> int:
    """How many groups at the start of `groups` are an amount after `$`, `£`, `€` (0 if none)."""
    if _CURRENCY_BEFORE_RE.search(text, max(0, groups[0].start - 2), groups[0].start) is None:
        return 0
    count = 1
    while count < len(groups) and _thousands(text, groups[count - 1], groups[count]):
        count += 1
    if count < len(groups) and _gap(text, groups[count - 1], groups[count]) == ".":
        count += 1 if len(groups[count].digits) <= _DECIMALS else 0
    return count


def _gap(text: str, before: Piece, after: Piece) -> str:
    return text[before.end : after.start]


def _thousands(text: str, before: Piece, after: Piece) -> bool:
    return _gap(text, before, after) == "," and len(after.digits) == _THOUSANDS


def _days_before_month(text: str, groups: Sequence[Piece]) -> int:
    """How many groups at the end of `groups` are day numbers before a month name."""
    if _MONTH_AFTER_RE.match(text, groups[-1].end) is None:
        return 0
    count = 0
    while count < len(groups) and int(groups[-count - 1].digits) <= _MAX_DAY:
        count += 1
    return count


def _number_groups(text: str, folded: str, groups: Sequence[Piece]) -> Sequence[Piece]:
    """`groups` of one stretch without a date, the days before a month and the amounts."""
    date = _DATE_RE.fullmatch(text, groups[0].start, groups[-1].end) is not None
    if date and not keyword_before(folded, groups[0].start):
        return []
    head = _amount_before(folded, groups)
    tail = max(_amount_after(folded, groups), _days_before_month(folded, groups))
    return groups[head : len(groups) - tail]


def _outside_time(
    text: str, groups: Sequence[Piece], times: Sequence[tuple[int, int]]
) -> list[Piece | None]:
    """`groups` with those inside a clock time (`times`, sorted `(start, end)`) replaced by None."""
    starts = [start for start, _ in times]

    def in_time(group: Piece) -> bool:
        index = bisect_right(starts, group.start) - 1
        return index >= 0 and group.end <= times[index][1]

    return [
        None
        if in_time(group)
        or text[group.start - 1 : group.start] == ":"
        or text[group.end : group.end + 1] == ":"
        else group
        for group in groups
    ]


def _merged(text: str, groups: Sequence[Piece | None]) -> list[Piece]:
    """Neighbouring kept groups with only whitespace or a hyphen between them become one piece."""
    merged: list[Piece] = []
    previous: Piece | None = None
    for group in groups:
        if group is None:
            previous = None
            continue
        if previous is not None and _MERGE_RE.fullmatch(text, previous.end, group.start):
            last = merged.pop()
            merged.append(Piece(last.start, group.end, last.digits + group.digits))
        else:
            merged.append(group)
        previous = group
    return merged


def pieces_of(
    text: str,
    folded: str,
    leftovers: Sequence[DigitRun],
    claimed: Sequence[Span],
    protected: Sequence[Ranged] = (),
) -> list[Piece]:
    """The digit pieces of the leftover stretches, outside `claimed` and the protected booking
    spans, minus times, dates, days before a month and amounts.

    `folded` is `en_casefold(text)`. A stretch can reach into a span another detector claimed; it
    is cut around those first.
    """
    found: list[Piece] = []
    times = [(match.start(), match.end()) for match in _TIME_RE.finditer(text)]
    owned, booked = RangeIndex(claimed), RangeIndex(protected)
    for run in leftovers:
        for start, end in cut_around(run.start, run.end, owned.within(run.start, run.end)):
            groups = stretch_groups(text, start, end)
            if not groups:
                continue
            kept = _outside_time(text, _number_groups(text, folded, groups), times)
            found.extend(
                _merged(
                    text,
                    [
                        group
                        if group is not None and not booked.overlaps(group.start, group.end)
                        else None
                        for group in kept
                    ],
                )
            )
    return found


def short_gap(text: str, start: int, end: int) -> bool:
    """True if `text[start:end]` is at most three short words (punctuation is free)."""
    gap = text[start:end]
    words = [word for word in gap.split() if any(char.isalnum() for char in word)]
    return (
        len(words) <= _MAX_GAP_WORDS
        and all(len(word) <= _MAX_GAP_WORD_CHARS for word in words)
        and not any(char.isdigit() for char in gap)
        and ":" not in gap
        and "[" not in gap
    )


def _skippable(text: str, pieces: Sequence[Piece], index: int) -> bool:
    """A piece a path may step over: one spoken word (`one` of `one moment`) or a repeat."""
    piece = pieces[index]
    raw = text[piece.start : piece.end]
    spoken = raw.isalpha() and len(raw) <= _MAX_GAP_WORD_CHARS
    return spoken or (index > 0 and pieces[index - 1].digits == piece.digits)


@dataclass(frozen=True)
class _Rules:
    shape: Callable[[Piece], bool]
    limit: Callable[[Piece], int]
    stops: RangeIndex
    may_skip: Callable[[Piece], bool]
    gaps: dict[tuple[int, int], bool] = field(default_factory=dict)  # memo for one walk

    def crossable(self, text: str, start: int, end: int) -> bool:
        key = (start, end)
        if key not in self.gaps:
            self.gaps[key] = short_gap(text, start, end) and not self.stops.overlaps(start, end)
        return self.gaps[key]


def _any_piece(_piece: Piece) -> bool:
    return True


def _default_limit(_piece: Piece) -> int:
    return _MAX_PATH_PIECES


def _crossable(text: str, pieces: Sequence[Piece], last: int, target: int, rules: _Rules) -> bool:
    """The gaps from `pieces[last]` to `pieces[target]` (around a skipped piece) are short."""
    edges = [pieces[last], *pieces[last + 1 : target], pieces[target]]
    return all(rules.crossable(text, before.end, after.start) for before, after in pairwise(edges))


def _paths(
    text: str,
    pieces: Sequence[Piece],
    first: int,
    rules: _Rules,
) -> Iterator[tuple[int, ...]]:
    """Every path of piece indices that starts at `first` and crosses only short gaps."""
    stack: list[tuple[tuple[int, ...], int, int]] = [((first,), len(pieces[first].digits), 0)]
    limit = rules.limit(pieces[first])
    max_skips = _MAX_PATH_SKIPS if rules.may_skip(pieces[first]) else 0
    while stack:
        path, size, skips = stack.pop()
        yield path
        if len(path) >= limit:
            continue
        last = path[-1]
        for step in (1, 2):
            target = last + step
            if target >= len(pieces):
                break
            if step == 2 and (skips >= max_skips or not _skippable(text, pieces, last + 1)):  # noqa: PLR2004
                break
            grown = size + len(pieces[target].digits)
            if (
                grown <= _MAX_PATH_DIGITS
                and rules.shape(pieces[target])
                and _crossable(text, pieces, last, target, rules)
            ):
                stack.append(((*path, target), grown, skips + step - 1))


def validated_paths[T](  # noqa: PLR0913
    text: str,
    pieces: Sequence[Piece],
    accepts: Callable[[Piece, Piece, str], T | None],
    candidates: Callable[[Piece], bool],
    *,
    shape: Callable[[Piece], bool] = _any_piece,
    limit: Callable[[Piece], int] = _default_limit,
    stops: Sequence[Ranged] = (),
    may_skip: Callable[[Piece], bool] = _any_piece,
) -> list[tuple[tuple[int, ...], T]]:
    """Paths (piece indices, skipped pieces left out) that `accepts`, with its answer; longest
    wins.

    `candidates(piece)` pre-selects the pieces worth starting from (a keyword is near); `accepts`
    gets the first and the last piece and the joined digits and answers None to refuse. Paths do
    not overlap. `shape(piece)` says which pieces a path may hold (a skipped piece is exempt),
    `limit(first)` is the most pieces a path from `first` may have, `may_skip(first)` whether it
    may step over a piece at all, and a path never crosses a range of `stops`.
    """
    rules = _Rules(shape, limit, RangeIndex(stops), may_skip)
    found: list[tuple[tuple[int, ...], T]] = []
    index = 0
    while index < len(pieces):
        best: tuple[tuple[int, ...], T, int] | None = None
        if shape(pieces[index]) and candidates(pieces[index]):
            for path in _paths(text, pieces, index, rules):
                joined = "".join(pieces[i].digits for i in path)
                if len(path) < 2 or (best is not None and len(joined) <= best[2]):  # noqa: PLR2004
                    continue
                answer = accepts(pieces[index], pieces[path[-1]], joined)
                if answer is not None:
                    best = (path, answer, len(joined))
        if best is None:
            index += 1
        else:
            found.append((best[0], best[1]))
            index = best[0][-1] + 1
    return found
