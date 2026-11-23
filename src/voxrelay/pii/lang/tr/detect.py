"""Find number-shaped PII (TCKN, card, IBAN, phone) and e-mail addresses in text (pure).

Detection runs on a normalized copy (number words as digits, Unicode digits and whitespace folded,
zero-width characters dropped); every span is mapped back to the original text. No value is ever
placed in a repr or an exception message.

A validated number must stand in its own digit run: a window never takes in a digit group that lies
inside a protected booking span (`voxrelay.pii.lang.tr.temporal`), so a list of hours
(`saat 12, 15, 17, ...`) is never a card whatever its Luhn sum is.

Nothing here is cached: a digit string or a text outlives its call nowhere in memory.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final

from voxrelay.pii.lang.tr.emails import find_emails
from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.lang.tr.temporal import protected_ranges, raw_spans
from voxrelay.pii.lang.tr.validators import phone_kind, tckn_valid, tr_iban_valid
from voxrelay.pii.model import Detector, PiiType, Ranged, Region, Span, overlaps
from voxrelay.pii.normalize import Normalized
from voxrelay.pii.text import tr_casefold
from voxrelay.pii.validators import card_valid

_GROUP_RE: Final = re.compile(r"[0-9]+")
_SEP_RE: Final = re.compile(r"[\s\-./()]{1,2}|,\s?")
_IBAN_PREFIX_RE: Final = re.compile(r"(?<![^\W\d_])(?:t\.?\s?r\.?|te\s{1,2}re|tere)[\s:.\-]{0,3}\Z")
_PREFIX_LOOKBACK: Final = 16
_LEADERS: Final = "+("
_MAX_DIGITS: Final = 24
_TCKN_LEN: Final = 11
# Lengths a validator can accept: 10 to 12 (phone, TCKN), 13 to 19 (card), 24 (IBAN).
# What may stand between the pieces of a dictated number: hesitations (`ııı`, `eee`, `hmm`) and
# the back-channel words of a phone call. Any other word is content, not a pause.
_FILLER_RE: Final = re.compile(
    r"[ıiueaoöü]{1,5}|[hm]{2,}|evet|tamam(?:dır)?|yani|peki|şey|işte|ya|hı|he|hayır|tmm|okey?|iyi"
)
_PUNCTUATION: Final = ".,;:!?…-"
_MAX_GAP_TOKENS: Final = 3
_MAX_GAP_CHARS: Final = 24
_CLASSIFIED_LENGTHS: Final = frozenset({10, 11, 12, *range(13, 20), 24})


def _is_filler(token: str) -> bool:
    word = tr_casefold(token).strip(_PUNCTUATION)
    return not word or _FILLER_RE.fullmatch(word) is not None


def fillers_between(text: str, start: int, end: int) -> bool:
    """True if `text[start:end]` is a pause inside a dictated number: up to three filler tokens."""
    gap = text[start:end]
    return (
        len(gap.split()) <= _MAX_GAP_TOKENS
        and len(gap) <= _MAX_GAP_CHARS
        and all(_is_filler(token) for token in gap.split())
        and ":" not in gap
        and "[" not in gap
    )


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


@dataclass(frozen=True)
class _Hit:
    first: int
    last: int
    kind: PiiType
    detector: Detector
    prefix_start: int | None


def _runs(text: str) -> list[list[re.Match[str]]]:
    runs: list[list[re.Match[str]]] = []
    for match in _GROUP_RE.finditer(text):
        if runs and _SEP_RE.fullmatch(text[runs[-1][-1].end() : match.start()]):
            runs[-1].append(match)
        else:
            runs.append([match])
    return runs


def classify_digits(digits: str, iban_prefix: bool) -> tuple[PiiType, Detector] | None:
    """The kind of number a validator accepts `digits` as (`iban_prefix`: a `TR` came before)."""
    if len(digits) not in _CLASSIFIED_LENGTHS:
        return None
    if iban_prefix and tr_iban_valid(digits):
        return PiiType.IBAN, Detector.IBAN_MOD97
    if tckn_valid(digits):
        return PiiType.TCKN, Detector.TCKN_CHECKSUM
    if card_valid(digits):
        return PiiType.CARD, Detector.LUHN
    if phone_kind(digits) is not None:
        return PiiType.PHONE, Detector.REGEX
    return None


def iban_prefix_start(folded: str, group_start: int) -> int | None:
    """Where a `TR` prefix right before `group_start` begins in the casefolded text, if any."""
    begin = max(0, group_start - _PREFIX_LOOKBACK)
    found = _IBAN_PREFIX_RE.search(folded[begin:group_start])
    return None if found is None else begin + found.start()


def _fits_prefix(kind: PiiType, after_tr: bool) -> bool:
    """In a run that starts after a `TR` only an IBAN is claimed.

    A card- or phone-shaped slice of a dictated IBAN must not be masked alone and leave the rest.
    """
    return not after_tr or kind is PiiType.IBAN


Classifier = Callable[[str, bool], tuple[PiiType, Detector] | None]


def _memoised() -> Classifier:
    """`classify_digits` with a memo that lives as long as one scan (nothing outlives the call)."""
    memo: dict[tuple[str, bool], tuple[PiiType, Detector] | None] = {}

    def classify(digits: str, iban_prefix: bool) -> tuple[PiiType, Detector] | None:
        key = (digits, iban_prefix)
        if key not in memo:
            memo[key] = classify_digits(digits, iban_prefix)
        return memo[key]

    return classify


@dataclass(frozen=True)
class _Scanner:
    folded: str  # the casefolded detection copy
    classify: Classifier


def _find_window(
    run: Sequence[re.Match[str]],
    first: int,
    scanner: _Scanner,
    *,
    after_tr: bool,
    guarded: Sequence[bool],
) -> _Hit | None:
    folded, classify = scanner.folded, scanner.classify
    prefix = iban_prefix_start(folded, run[first].start())
    candidates: list[str] = []
    digits = ""
    for index in range(first, len(run)):
        digits += run[index].group()
        if len(digits) > _MAX_DIGITS or guarded[index]:
            break
        candidates.append(digits)
    for offset in reversed(range(len(candidates))):
        found = classify(candidates[offset], prefix is not None)
        if found is not None and _fits_prefix(found[0], after_tr):
            return _Hit(first, first + offset, found[0], found[1], prefix)
    return None


def _scan_run(
    run: Sequence[re.Match[str]],
    scanner: _Scanner,
    *,
    after_tr: bool,
    protected: Sequence[Ranged],
) -> tuple[list[_Hit], list[list[re.Match[str]]]]:
    guarded = [overlaps(match.start(), match.end(), protected) for match in run]
    hits: list[_Hit] = []
    stretches: list[list[re.Match[str]]] = []
    pending: list[re.Match[str]] = []
    index = 0
    while index < len(run):
        hit = _find_window(run, index, scanner, after_tr=after_tr, guarded=guarded)
        if hit is None:
            pending.append(run[index])
            index += 1
            continue
        if pending:
            stretches.append(pending)
            pending = []
        hits.append(hit)
        index = hit.last + 1
    if pending:
        stretches.append(pending)
    return hits, stretches


def _hit_span(hit: _Hit, run: Sequence[re.Match[str]], norm: Normalized) -> Span:
    start = run[hit.first].start()
    if hit.prefix_start is not None:
        start = hit.prefix_start
    elif hit.first == 0:
        lead = 0
        while lead < len(_LEADERS) and start - lead > 0 and norm.text[start - lead - 1] in _LEADERS:
            lead += 1
        start -= lead
    raw_start, raw_end = norm.to_raw(start, run[hit.last].end())
    return Span(raw_start, raw_end, hit.kind, hit.detector)


def _stretch_run(stretch: Sequence[re.Match[str]], norm: Normalized) -> DigitRun:
    start, end = norm.to_raw(stretch[0].start(), stretch[-1].end())
    return DigitRun(start, end, "".join(match.group() for match in stretch))


def _scan(norm: Normalized, protected: Sequence[Ranged]) -> NumberScan:
    folded = tr_casefold(norm.text)
    scanner = _Scanner(folded, _memoised())
    validated: list[Span] = []
    leftovers: list[DigitRun] = []
    after_tr = False  # the run (or the pause-joined run before it) follows a `TR`
    previous_end = 0
    for run in _runs(norm.text):
        after_tr = iban_prefix_start(folded, run[0].start()) is not None or (
            after_tr and fillers_between(norm.text, previous_end, run[0].start())
        )
        previous_end = run[-1].end()
        hits, stretches = _scan_run(run, scanner, after_tr=after_tr, protected=protected)
        validated.extend(_hit_span(hit, run, norm) for hit in hits)
        leftovers.extend(_stretch_run(stretch, norm) for stretch in stretches)
    return NumberScan(tuple(validated), tuple(leftovers))


def scan_numbers(text: str) -> NumberScan:
    """Validated number spans plus the digit stretches no validator claimed."""
    norm = normalize_numbers(text)
    return _scan(norm, protected_ranges(norm))


@dataclass(frozen=True)
class Detected:
    """Everything the validators and the e-mail rule found, and the digits nothing claimed."""

    validated: tuple[Span, ...]  # e-mails and validated numbers, sorted, none overlapping
    leftovers: tuple[DigitRun, ...]


def _united_with_emails(spans: Sequence[Span]) -> tuple[Span, ...]:
    """Spans that overlap an e-mail become one e-mail over their union; the rest stay as they are.

    A number the address reaches into (`0532 212 34 56@gmail.com`) must not leave its first half.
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
    """E-mails first; a validated number overlapping one is folded into it (one span, the union).

    `norm` is `normalize_numbers(text)` and `ranges` its `protected_ranges`, if the caller has
    them already (a masking pass computes both once).
    """
    norm = normalize_numbers(text) if norm is None else norm
    ranges = protected_ranges(norm) if ranges is None else ranges
    scan = _scan(norm, ranges)
    emails = find_emails(
        (norm, normalize_numbers(text, words=False)), scan.validated, raw_spans(norm, ranges)
    )
    return Detected(_united_with_emails([*emails, *scan.validated]), scan.leftovers)


def joins_digits(text: str, start: int, end: int) -> bool:
    """True if `text[start:end]` may stand inside one dictated number: a separator or fillers."""
    return fillers_between(text, start, end) or _SEP_RE.fullmatch(text[start:end]) is not None


def detect_emails(text: str) -> tuple[Span, ...]:
    """Written, spoken and partial e-mail addresses; overlapping matches are united."""
    norm = normalize_numbers(text)
    ranges = protected_ranges(norm)
    return find_emails(
        (norm, normalize_numbers(text, words=False)),
        _scan(norm, ranges).validated,
        raw_spans(norm, ranges),
    )


def detect_validated(text: str) -> tuple[Span, ...]:
    """E-mails plus validated numbers that do not overlap an e-mail, sorted."""
    return detect_all(text).validated
