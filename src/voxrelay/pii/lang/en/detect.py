"""Find number-shaped PII (card, phone, SSN, IBAN) in English text (pure).

Detection runs on a normalized copy (number words as digits, Unicode digits and whitespace folded,
zero-width characters dropped; see `voxrelay.pii.lang.en.numbers`); every span is mapped back to
the original text. No value is ever placed in a repr or an exception message.

- Card: shared Luhn, 13 to 19 digits (`CARD`, `luhn`).
- Phone: NANP (10 digits, or 11 led by `1`) and UK (`0...`, `44...`), see
  `voxrelay.pii.lang.en.validators` (`PHONE`, `regex`). A leading `+` or `(` is in the span.
- SSN: only written as `AAA-GG-SSSS` or `AAA GG SSSS` (one separator, used twice); a bare nine
  digit run is an SSN only when the context rule asks (`voxrelay.pii.lang.en.context`).
- IBAN: a written two-letter upper-case country glued to the check digits (`DE89 3704 ...`),
  shared mod-97. Letters inside the BBAN (`GB82 WEST ...`) are out of scope.

A digit run is a chain of digit groups joined by a separator (`, `, `-`, `.`, `(`, `)`, a space,
a spaced dash) or by up to three filler tokens (`uh`, `um`, `okay`, `and`, `sorry`, the read-back
`got it`, the back-channels `yep`, `mm-hmm`, `uh-huh`, `sure`, `thanks`, `go on`, `cheers`, ...):
a dictated number has pauses in it. A lone `oh`/`o` that the normalizer left as a
word (`five five five, oh, one`, `sort code twenty, oh oh, oh oh`) is a zero when it is chained
to a real digit group; a chain of nothing but `oh`s is an interjection. `o'clock` never holds a
zero.

Windows are leftmost-longest: from each group the longest stretch a validator accepts is taken. A
dictation that repeats a group (`two one two, two one two, five five five ...`) can make a valid
window end early, or a group said before it (`212 212 555 0123`) can make it start late. The
groups of the run that no window claimed and that stand right before or after a window join it, up
to the first group inside a protected span (over-mask rather than leave `212 [PHONE]-45-6789`):
the run is one dictation. A run with no window at all is the context rule's (nine digits or more
are a `NUMBER` even without a keyword, `voxrelay.pii.lang.en.context`).

A validated number must stand in its own digit run: a window never takes in a digit group that lies
inside a protected booking span (`voxrelay.pii.lang.en.temporal`), so a list of hours is never a
card whatever its Luhn sum is. Every regex is bounded; a long text costs linear time. Nothing here
is cached: a digit string or a text outlives its call nowhere in memory.
"""

import re
from bisect import bisect_left
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import Final

from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.temporal import protected_ranges
from voxrelay.pii.lang.en.validators import phone_kind_en, ssn_valid
from voxrelay.pii.model import Detector, PiiType, Ranged, Region, Span
from voxrelay.pii.normalize import Normalized
from voxrelay.pii.text import en_casefold
from voxrelay.pii.validators import card_valid, iban_mod97_valid

_GROUP_RE: Final = re.compile(
    r"(?P<digits>[0-9]+)"
    r"|(?<![^\W\d_])(?P<zero>oh?)(?![^\W\d_]|['\u2019]|\s{1,3}clock(?![^\W\d_]))"
)
_SEP_RE: Final = re.compile(r"[\s\-./()]{1,2}|,\s?|\s[\-\u2013]\s")
_SSN_SEPARATORS: Final = frozenset({"-", " "})
_SSN_GROUPS: Final = (3, 2, 4)
_LEADERS: Final = "+("
_MAX_DIGITS: Final = 32
_COUNTRY_LEN: Final = 2
# Lengths a phone, SSN or card validator can accept (an IBAN with its country is checked first).
_CLASSIFIED_LENGTHS: Final = frozenset(range(9, 20))
# What may stand between the pieces of a dictated number: hesitations and the back-channel words
# of a phone call. Any other word is content, not a pause.
# Two-word back-channels (`go on`, `thank you`, `all right`) count only as a whole phrase.
_FILLER_WORD = (
    r"(?:u+[hm]+|e+r+m*|h+m+|m+h+m+|m{2,}|m+-?h+m+|u+h+-?h+u+h+|h+u+h+|yeah|yes|yep|yup|okay|ok"
    r"|right|alright|sure|so|and|sorry|got|it|thanks|cheers|cool|perfect|great|lovely|fine|good"
    r"|go on|thank you|all right)"
)
_FILLERS_RE: Final = re.compile(rf"{_FILLER_WORD}(?: {_FILLER_WORD}){{0,2}}")
_PUNCTUATION: Final = ".,;:!?…-"
_MAX_GAP_TOKENS: Final = 3
_MAX_GAP_CHARS: Final = 24


def fillers_between(text: str, start: int, end: int) -> bool:
    """True if `text[start:end]` is a pause inside a dictated number: up to three filler tokens
    (hesitations, `got it`, and the back-channel words of a call: `yep`, `mm-hmm`, `go on`)."""
    if end - start > _MAX_GAP_CHARS:
        return False
    gap = text[start:end]
    tokens = gap.split()
    words = [word for word in (en_casefold(t).strip(_PUNCTUATION) for t in tokens) if word]
    return (
        len(tokens) <= _MAX_GAP_TOKENS
        and (not words or _FILLERS_RE.fullmatch(" ".join(words)) is not None)
        and ":" not in gap
        and "[" not in gap
    )


def joins_digits(text: str, start: int, end: int) -> bool:
    """True if `text[start:end]` may stand inside one dictated number: a separator or fillers."""
    return _SEP_RE.fullmatch(text, start, end) is not None or fillers_between(text, start, end)


class RangeIndex:
    """Ranges sorted once, so an overlap test costs a binary search, not a scan of all of them."""

    def __init__(self, ranges: Iterable[Ranged]) -> None:
        ordered = sorted((item.start, item.end) for item in ranges)
        self._starts = [start for start, _ in ordered]
        self._ranges = [Region(start, end) for start, end in ordered]
        self._reach: list[int] = []
        for _, end in ordered:
            self._reach.append(max(end, self._reach[-1]) if self._reach else end)

    def overlaps(self, start: int, end: int) -> bool:
        """True if `[start, end)` shares a character with one of the ranges."""
        index = bisect_left(self._starts, end) - 1
        return index >= 0 and self._reach[index] > start

    def within(self, start: int, end: int) -> list[Region]:
        """The ranges that may overlap `[start, end)` (all those that start before `end`, from the
        first one whose reach passes `start`)."""
        last = bisect_left(self._starts, end)
        first = bisect_left(self._reach, start + 1, 0, last)
        return self._ranges[first:last]


@dataclass(frozen=True)
class DigitGroup:
    """One digit group (or a zero said as `oh`) of the normalized copy; digits hidden in repr."""

    start: int
    end: int
    digits: str = field(repr=False)


@dataclass(frozen=True)
class DigitRun:
    """A stretch of digit groups in raw offsets; the digits never show in the repr."""

    start: int
    end: int
    digits: str = field(repr=False)


@dataclass(frozen=True)
class NumberScan:
    validated: tuple[Span, ...]
    leftovers: tuple[DigitRun, ...]


def _chains(text: str) -> list[list[DigitGroup]]:
    """Digit groups joined into runs; a run of nothing but spoken zeros is dropped."""
    chains: list[list[DigitGroup]] = []
    for match in _GROUP_RE.finditer(en_casefold(text)):
        group = DigitGroup(match.start(), match.end(), match.group("digits") or "0")
        if chains and joins_digits(text, chains[-1][-1].end, group.start):
            chains[-1].append(group)
        else:
            chains.append([group])
    return [chain for chain in chains if any(text[g.start].isdigit() for g in chain)]


def digit_groups(text: str) -> list[DigitGroup]:
    """The digit groups of a normalized copy, a spoken zero (`oh`) only next to real digits."""
    return [group for chain in _chains(text) for group in chain]


def classify_digits(
    digits: str, *, ssn: bool = False, country: str | None = None
) -> tuple[PiiType, Detector] | None:
    """The kind of number a validator accepts `digits` as.

    `ssn`: the digits were written in the SSN grouping or a context keyword asks for an SSN;
    `country`: the two upper-case letters written right before the digits (an IBAN).
    """
    if country is not None and iban_mod97_valid(country + digits):
        return PiiType.IBAN, Detector.IBAN_MOD97
    if len(digits) not in _CLASSIFIED_LENGTHS:
        return None
    if card_valid(digits):
        return PiiType.CARD, Detector.LUHN
    if phone_kind_en(digits) is not None:
        return PiiType.PHONE, Detector.REGEX
    if ssn and ssn_valid(digits):
        return PiiType.SSN, Detector.REGEX
    return None


def country_before(text: str, start: int) -> str | None:
    """Two upper-case ASCII letters glued to `start` that begin a word (an IBAN country), if any."""
    letters = text[max(0, start - _COUNTRY_LEN) : start]
    if len(letters) != _COUNTRY_LEN or not (letters.isascii() and letters.isupper()):
        return None
    if not letters.isalpha() or (start > _COUNTRY_LEN and text[start - 3].isalpha()):
        return None
    return letters


Classifier = Callable[[str, bool, str | None], tuple[PiiType, Detector] | None]


def _memoised() -> Classifier:
    """`classify_digits` with a memo that lives as long as one scan (nothing outlives the call)."""
    memo: dict[tuple[str, bool, str | None], tuple[PiiType, Detector] | None] = {}

    def classify(digits: str, ssn: bool, country: str | None) -> tuple[PiiType, Detector] | None:
        key = (digits, ssn, country)
        if key not in memo:
            memo[key] = classify_digits(digits, ssn=ssn, country=country)
        return memo[key]

    return classify


@dataclass(frozen=True)
class _Hit:
    first: int
    last: int
    kind: PiiType
    detector: Detector
    prefix_start: int | None  # where the IBAN country starts


@dataclass(frozen=True)
class _Scanner:
    text: str  # the normalized copy
    classify: Classifier


def _ssn_shape(text: str, run: Sequence[DigitGroup], first: int) -> bool:
    """`run[first:first + 3]` is written `AAA-GG-SSSS` or `AAA GG SSSS`."""
    window = run[first : first + 3]
    if tuple(len(group.digits) for group in window) != _SSN_GROUPS:
        return False
    gaps = {text[a.end : b.start] for a, b in pairwise(window)}
    return len(gaps) == 1 and gaps <= _SSN_SEPARATORS and text[window[0].start].isdigit()


def _find_window(
    run: Sequence[DigitGroup], first: int, scanner: _Scanner, guarded: Sequence[bool]
) -> _Hit | None:
    country = country_before(scanner.text, run[first].start)
    candidates: list[str] = []
    digits = ""
    for index in range(first, len(run)):
        digits += run[index].digits
        if len(digits) > _MAX_DIGITS or guarded[index]:
            break
        candidates.append(digits)
    for offset in reversed(range(len(candidates))):
        ssn = offset == len(_SSN_GROUPS) - 1 and _ssn_shape(scanner.text, run, first)
        found = scanner.classify(candidates[offset], ssn, country)
        if found is not None:
            prefix = run[first].start - _COUNTRY_LEN if found[0] is PiiType.IBAN else None
            return _Hit(first, first + offset, found[0], found[1], prefix)
    return None


def _edge(booked: Sequence[bool], indices: range) -> int:
    """How many groups of `indices` (walked in order) a hit beside them takes in: those before
    the first one in a booking span."""
    count = 0
    for index in indices:
        if booked[index]:
            break
        count += 1
    return count


def _absorb(
    run: Sequence[DigitGroup],
    hits: list[_Hit],
    stretches: Sequence[tuple[int, int]],
    booked: Sequence[bool],
) -> list[tuple[int, int]]:
    """Join the edges of each stretch to the hit beside them: its head to the hit right
    before it, its tail to the hit right after it (unless that is an IBAN with its country). A
    group in a booking span (even one `_guarded` released) is never taken in. `hits` is updated;
    what is left of the stretches is returned."""
    by_last = {hit.last: index for index, hit in enumerate(hits)}
    by_first = {hit.first: index for index, hit in enumerate(hits)}
    kept: list[tuple[int, int]] = []
    for start, end in stretches:
        first, last = start, end
        before, after = by_last.get(start - 1), by_first.get(end + 1)
        if before is not None:
            first += _edge(booked, range(first, last + 1))
            hits[before] = replace(hits[before], last=first - 1)
        if after is not None and hits[after].prefix_start is None:
            last -= _edge(booked, range(last, first - 1, -1))
            hits[after] = replace(hits[after], first=last + 1)
        if first <= last:
            kept.append((first, last))
    return kept


def _guarded(text: str, run: Sequence[DigitGroup], protected: RangeIndex) -> list[bool]:
    """Which groups of `run` a window may not take in: those inside a protected span.

    The temporal rules drop a spoken time that another digit group follows across a separator
    (`at two oh one, two one two` is a phone); across fillers (`at two oh one, uh, two one two`)
    they cannot see it, so a guarded block that the run goes on from through fillers is released
    here, unless it ends in a written clock (`4:30, uh, 5`).
    """
    inside = [protected.overlaps(group.start, group.end) for group in run]
    guarded = list(inside)
    released = False
    for index in reversed(range(len(run))):
        if not inside[index]:
            released = False
            continue
        if index + 1 < len(run) and not inside[index + 1]:
            start, after = run[index].start, run[index + 1].start
            clock = text[start - 1 : start] in {":", "."}
            released = not clock and _SEP_RE.fullmatch(text, run[index].end, after) is None
        guarded[index] = not released
    return guarded


def _scan_run(
    run: Sequence[DigitGroup], scanner: _Scanner, protected: RangeIndex
) -> tuple[list[_Hit], list[list[DigitGroup]]]:
    guarded = _guarded(scanner.text, run, protected)
    hits: list[_Hit] = []
    stretches: list[tuple[int, int]] = []
    pending: int | None = None  # where the unclaimed stretch being collected starts
    index = 0
    while index < len(run):
        hit = _find_window(run, index, scanner, guarded)
        if hit is None:
            pending = index if pending is None else pending
            index += 1
            continue
        if pending is not None:
            stretches.append((pending, index - 1))
            pending = None
        hits.append(hit)
        index = hit.last + 1
    if pending is not None:
        stretches.append((pending, len(run) - 1))
    booked = [protected.overlaps(group.start, group.end) for group in run]
    kept = _absorb(run, hits, stretches, booked) if hits else stretches
    return hits, [list(run[first : last + 1]) for first, last in kept]


def _hit_span(hit: _Hit, run: Sequence[DigitGroup], norm: Normalized) -> Span:
    start = run[hit.first].start
    if hit.prefix_start is not None:
        start = hit.prefix_start
    else:
        lead = 0
        while lead < len(_LEADERS) and start - lead > 0 and norm.text[start - lead - 1] in _LEADERS:
            lead += 1
        start -= lead
    raw_start, raw_end = norm.to_raw(start, run[hit.last].end)
    return Span(raw_start, raw_end, hit.kind, hit.detector)


def _stretch_run(stretch: Sequence[DigitGroup], norm: Normalized) -> DigitRun:
    start, end = norm.to_raw(stretch[0].start, stretch[-1].end)
    return DigitRun(start, end, "".join(group.digits for group in stretch))


def _scan(norm: Normalized, ranges: Sequence[Ranged]) -> NumberScan:
    scanner = _Scanner(norm.text, _memoised())
    protected = RangeIndex(ranges)
    validated: list[Span] = []
    leftovers: list[DigitRun] = []
    for run in _chains(norm.text):
        hits, stretches = _scan_run(run, scanner, protected)
        validated.extend(_hit_span(hit, run, norm) for hit in hits)
        leftovers.extend(_stretch_run(stretch, norm) for stretch in stretches)
    return NumberScan(tuple(validated), tuple(leftovers))


def scan_numbers(text: str) -> NumberScan:
    """Validated number spans plus the digit stretches no validator claimed."""
    norm = normalize_numbers(text)
    return _scan(norm, protected_ranges(norm))


@dataclass(frozen=True)
class Detected:
    """Everything the number validators found, and the digits nothing claimed."""

    validated: tuple[Span, ...]  # validated numbers, sorted, none overlapping
    leftovers: tuple[DigitRun, ...]


def united_with_emails(spans: Sequence[Span]) -> tuple[Span, ...]:
    """Spans that overlap an e-mail become one e-mail over their union; the rest stay as they are.

    A number the address reaches into (`212 555 0147@example.com`) must not leave its first half.
    """
    groups: list[list[Span]] = []
    reach = 0
    for span in sorted(spans):
        if groups and span.start < reach:
            groups[-1].append(span)
            reach = max(reach, span.end)
        else:
            groups.append([span])
            reach = span.end
    united: list[Span] = []
    for group in groups:
        if any(span.type is PiiType.EMAIL for span in group):
            end = max(span.end for span in group)
            united.append(Span(group[0].start, end, PiiType.EMAIL, Detector.REGEX))
        else:
            united.extend(group)
    return tuple(united)


def detect_all(
    text: str, norm: Normalized | None = None, ranges: tuple[Region, ...] | None = None
) -> Detected:
    """Validated numbers and the leftover digit stretches (no e-mails: the pack unites those).

    `norm` is `normalize_numbers(text)` and `ranges` its `protected_ranges`, if the caller has
    them already (a masking pass computes both once).
    """
    norm = normalize_numbers(text) if norm is None else norm
    ranges = protected_ranges(norm) if ranges is None else ranges
    scan = _scan(norm, ranges)
    return Detected(scan.validated, scan.leftovers)
