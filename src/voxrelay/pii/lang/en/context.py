"""The English number context rule (pure): digits a validator rejected, next to a keyword, are PII.

A digit stretch no validator claimed is masked as `NUMBER` when a keyword stands within
`CONTEXT_BEFORE_TOKENS` tokens before it or `CONTEXT_AFTER_TOKENS` tokens after it and it has
enough digits for that keyword. Keywords are whole words, plural or possessive allowed (`phones`,
`card's`; `phonetic` is not one):

- `phone`, `telephone`, `number`, `cell`, `mobile`, `landline`, `card`, `account`, `acct`,
  `routing`, `insurance`, `policy`, `member`, `id`, `reference`, `ref`, `iban`, `security`,
  `area code`, `callback`, `call me at`, `reach me on`, `text me on`, `ring me on` (a local
  `555 0123` has seven): seven digits or more (`CONTEXT_MIN_DIGITS`, like Turkish; it masks some
  order numbers too and fails safe);
- `social`, `ssn`: seven too, and a nine digit cluster is an `SSN` (checked with the SSN rules
  first, an `SSN` from the context rule when they refuse it: over-mask);
- `sort code`: six (`20-00-00`);
- `zip`, `zip code`: five, in the short window (`CODE_BEFORE_TOKENS`, `CODE_AFTER_TOKENS`);
- `cvv`, `cvc`, `cv2`, `csc`, `pin`, `security code`, `code on the back`, `digits on the back`:
  three, in the short window. A card code must never leak, so three digits after one are always
  masked. `security number` is the same (after a card it is the code), and nine digits after it
  are an `SSN` as after `social`;
- `exp`, `expiry`, `expires`, `expiration`: three (`oh four twenty-eight`), in a short window; an
  expiry date the booking rules protect is masked whole (`voxrelay.pii.lang.en.context_expiry`);
- `extension`, `ext`, `ending`, `ending in`, `last four`: three (the partial number people read
  out: `card ending in 4444`), in the shortest window (`PARTIAL_BEFORE_TOKENS`).

Tokens, not characters, so a long filler does not make a number escape; a span another detector
claimed counts as one token, and a keyword inside such a span is gone, because that is what the
masked text shows (the masker runs to a fixed point, but the first pass should already see what
the second will). A placeholder (`[PHONE]`) is never a keyword.

Numbers dictated in pieces leave several short digit groups. Pieces separated by a separator or at
most three filler tokens are one cluster, judged as a whole; the validators run on it too. A
second, stricter join crosses up to three short words of any kind (`two one two, got it, five five
five, got it, ...`) when the digits then form a valid phone, card or SSN, or have enough digits for
a keyword in the plain windows and no claimed span between (`sort code 12-34, got it, 56` is a
`NUMBER`; `voxrelay.pii.lang.en.pieces`). Clock times, numeric dates, day numbers before a month and
amounts are never digits for this rule, so a booking phrase or a price near a keyword is left
alone. The same holds for everything inside a protected booking span
(`voxrelay.pii.lang.en.temporal`): those digits are not pieces, and no cluster or read-back join
crosses one.

The read-back join is the loosest rule, so it is the most bounded: only pieces of 2 to 7 digits
(a hundred hour numbers in a row are not a phone), at most `MAX_JOINED_GROUPS` of them, and a card
only from pieces of exactly 4 digits. It needs no keyword when the validators are the evidence: a
valid phone, a Luhn card in pieces of four or an SSN said in the exact `AAA, GG, SSSS` pieces
(`two one two, yep, five five five, yep, oh one two three`); a plain `NUMBER` always needs one.
A run of nine or more digits glued to a clock hour that no booking rule can claim
(`... 1111 12 pm`) is a `NUMBER` too (`voxrelay.pii.lang.en.context_glued`). Every regex is
bounded; nothing is cached.
"""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Final

from voxrelay.pii.lang.en.context_expiry import expiry_spans
from voxrelay.pii.lang.en.context_glued import glued_hour_spans
from voxrelay.pii.lang.en.detect import DigitRun, RangeIndex, classify_digits, joins_digits
from voxrelay.pii.lang.en.pieces import Piece, pieces_of, validated_paths
from voxrelay.pii.lang.en.temporal import protected_in
from voxrelay.pii.model import Detector, PiiType, Ranged, Span, drop_covered
from voxrelay.pii.text import en_casefold

CONTEXT_MIN_DIGITS: Final = 7
CONTEXT_BEFORE_TOKENS: Final = 15
CONTEXT_AFTER_TOKENS: Final = 8
SORT_CODE_MIN_DIGITS: Final = 6
ZIP_MIN_DIGITS: Final = 5
CODE_MIN_DIGITS: Final = 3
CODE_BEFORE_TOKENS: Final = 10
CODE_AFTER_TOKENS: Final = 4
EXPIRY_BEFORE_TOKENS: Final = 8
PARTIAL_BEFORE_TOKENS: Final = 6
PARTIAL_AFTER_TOKENS: Final = 2
MAX_JOINED_GROUPS: Final = 6
LONG_RUN_DIGITS: Final = 9
_SSN_DIGITS: Final = 9
_PATH_SLACK_TOKENS: Final = 40
_SSN_PIECES: Final = (3, 2, 4)
_MIN_GROUP_DIGITS: Final = 2
_MAX_GROUP_DIGITS: Final = 7
_CARD_GROUP_DIGITS: Final = 4


class _Cue(Enum):
    """What kind of keyword stands near a number; it sets the digits needed and the window."""

    GENERAL = "general"
    SSN = "ssn"
    SORT_CODE = "sort_code"
    ZIP = "zip"
    CODE = "code"
    SECURITY_NUMBER = "security_number"
    EXPIRY = "expiry"
    PARTIAL = "partial"


@dataclass(frozen=True)
class _Rule:
    min_digits: int
    before: int
    after: int


_RULES: Final[Mapping[_Cue, _Rule]] = {
    _Cue.GENERAL: _Rule(CONTEXT_MIN_DIGITS, CONTEXT_BEFORE_TOKENS, CONTEXT_AFTER_TOKENS),
    _Cue.SSN: _Rule(CONTEXT_MIN_DIGITS, CONTEXT_BEFORE_TOKENS, CONTEXT_AFTER_TOKENS),
    _Cue.SORT_CODE: _Rule(SORT_CODE_MIN_DIGITS, CONTEXT_BEFORE_TOKENS, CONTEXT_AFTER_TOKENS),
    _Cue.ZIP: _Rule(ZIP_MIN_DIGITS, CODE_BEFORE_TOKENS, CODE_AFTER_TOKENS),
    _Cue.CODE: _Rule(CODE_MIN_DIGITS, CODE_BEFORE_TOKENS, CODE_AFTER_TOKENS),
    _Cue.SECURITY_NUMBER: _Rule(CODE_MIN_DIGITS, CODE_BEFORE_TOKENS, CODE_AFTER_TOKENS),
    _Cue.EXPIRY: _Rule(CODE_MIN_DIGITS, EXPIRY_BEFORE_TOKENS, CODE_AFTER_TOKENS),
    _Cue.PARTIAL: _Rule(CODE_MIN_DIGITS, PARTIAL_BEFORE_TOKENS, PARTIAL_AFTER_TOKENS),
}
_SSN_CUES: Final = frozenset({_Cue.SSN, _Cue.SECURITY_NUMBER})

_NOT_LETTER_BEFORE = r"(?<![^\W\d_])(?<!\[)"
_END = r"(?:['\u2019]s|s['\u2019]?)?(?![^\W_])"
_GAP = r"\s{1,3}"
_BACK = rf"{_GAP}the{_GAP}back"
# Longer keywords first: `social security number` is one SSN cue, `security code` a code cue.
_KEYWORD_RE: Final = re.compile(
    _NOT_LETTER_BEFORE
    + rf"(?:(?P<ssn>social(?:{_GAP}security)?(?:{_GAP}number)?|ssn)"
    + rf"|(?P<security_number>security{_GAP}number)"
    + rf"|(?P<code>cvv|cvc|cv2|csc|pin|security{_GAP}code|(?:code|digits?){_GAP}on{_BACK})"
    + rf"|(?P<sort_code>sort{_GAP}code)"
    + rf"|(?P<zip>zip(?:{_GAP}?code)?)"
    + r"|(?P<expiry>exp(?:ir(?:y|es|ed|ing|ation))?)"
    + rf"|(?P<partial>ext(?:ension)?|ending(?:{_GAP}(?:in|with))?|last{_GAP}(?:four|4)"
    + rf"(?:{_GAP}digits)?)"
    + rf"|(?P<general>area{_GAP}code|(?:call|reach|text|ring){_GAP}me(?:{_GAP}back)?{_GAP}(?:at|on)"
    + r"|call\s?back|(?:tele|cell)?phone|number|cell|mobile|landline|card|account|acct|routing"
    + r"|insurance|policy|member|id|reference|ref|iban|security))"
    + _END
)
_TOKEN_RE: Final = re.compile(r"\S+")


@dataclass(frozen=True)
class _Cluster:
    start: int
    end: int
    digits: str = field(repr=False)


def _joinable(
    text: str, before: Piece, after: Piece, claimed: RangeIndex, protected: RangeIndex
) -> bool:
    return (
        joins_digits(text, before.end, after.start)
        and not claimed.overlaps(before.end, after.start)
        and not protected.overlaps(before.end, after.start)
    )


def _clusters(
    text: str, pieces: Sequence[Piece], claimed: RangeIndex, protected: RangeIndex
) -> list[_Cluster]:
    clusters: list[_Cluster] = []
    previous: Piece | None = None
    for piece in pieces:
        if previous is not None and _joinable(text, previous, piece, claimed, protected):
            last = clusters.pop()
            clusters.append(_Cluster(last.start, piece.end, last.digits + piece.digits))
        else:
            clusters.append(_Cluster(piece.start, piece.end, piece.digits))
        previous = piece
    return clusters


@dataclass(frozen=True)
class _Tokens:
    starts: list[int]  # counted tokens: a claimed span is one
    keywords: Mapping[_Cue, list[int]]  # character offsets of each cue outside claimed spans

    def at(self, position: int) -> int:
        return bisect_right(self.starts, position) - 1

    def near_cue(self, cue: _Cue, start: int, end: int, slack: int = 0) -> bool:
        """A keyword of `cue` inside `[start, end)`, shortly before it or shortly after it."""
        rule, offsets = _RULES[cue], self.keywords[cue]
        index = bisect_left(offsets, end)
        if index > 0 and self.at(start) - self.at(offsets[index - 1]) <= rule.before + slack:
            return True  # a negative distance: the keyword is inside the range
        return index < len(offsets) and self.at(offsets[index]) - self.at(end - 1) <= (
            rule.after + slack
        )

    def cues(self, start: int, end: int, slack: int = 0) -> set[_Cue]:
        return {cue for cue in _Cue if self.near_cue(cue, start, end, slack)}


def _tokens(text: str, folded: str, claimed: Sequence[Span]) -> _Tokens:
    starts = [match.start() for match in _TOKEN_RE.finditer(text)]
    keywords: dict[_Cue, list[int]] = {cue: [] for cue in _Cue}
    for match in _KEYWORD_RE.finditer(folded):
        keywords[_Cue(match.lastgroup)].append(match.start())
    return _Tokens(
        drop_covered(starts, claimed, keep_start=True),
        {cue: drop_covered(found, claimed, keep_start=False) for cue, found in keywords.items()},
    )


def _kind(digits: str, cues: set[_Cue]) -> tuple[PiiType, Detector] | None:
    """The validated kind of `digits`; an SSN when an SSN keyword is near."""
    ssn = bool(cues & _SSN_CUES)
    found = classify_digits(digits, ssn=ssn)
    if found is None and ssn and len(digits) == _SSN_DIGITS:
        return PiiType.SSN, Detector.CONTEXT
    return found


def _span(cluster: _Cluster, cues: set[_Cue]) -> Span:
    found = _kind(cluster.digits, cues)
    if found is None:
        return Span(cluster.start, cluster.end, PiiType.NUMBER, Detector.CONTEXT)
    return Span(cluster.start, cluster.end, found[0], found[1])


def _enough(cluster: _Cluster, cues: set[_Cue]) -> bool:
    return any(len(cluster.digits) >= _RULES[cue].min_digits for cue in cues)


def _dictated(piece: Piece) -> bool:
    """A piece of the size people read out between read-back words (2 to 6 digits)."""
    return _MIN_GROUP_DIGITS <= len(piece.digits) <= _MAX_GROUP_DIGITS


def _max_groups(_piece: Piece) -> int:
    return MAX_JOINED_GROUPS


def _anywhere(_piece: Piece) -> bool:
    return True


def _read_back_kind(
    joined: str, inside: Sequence[Piece], cues: set[_Cue]
) -> tuple[PiiType, Detector] | None:
    """The validated kind of a read-back: a phone, a card only in groups of four, an SSN when a
    keyword asks or the pieces are said `AAA, GG, SSSS`. No keyword is needed: a validator or the
    exact shape is the evidence."""
    sizes = tuple(len(piece.digits) for piece in inside)
    found = classify_digits(joined, ssn=bool(cues & _SSN_CUES) or sizes == _SSN_PIECES)
    cards_in_fours = all(size == _CARD_GROUP_DIGITS for size in sizes)
    return None if found is not None and found[0] is PiiType.CARD and not cards_in_fours else found


def _relaxed(
    text: str,
    pieces: Sequence[Piece],
    tokens: _Tokens,
    claimed: RangeIndex,
    protected: Sequence[Ranged],
) -> list[Span]:
    """Valid phones, SSNs (and cards in pieces of four) dictated across read-back words, and
    `NUMBER`s with enough digits for their keyword."""
    starts = [piece.start for piece in pieces]
    memo: dict[int, bool] = {}

    def near(first: Piece) -> bool:
        """A keyword within reach of any path from `first`; without one a path skips nothing."""
        if first.start not in memo:
            memo[first.start] = bool(tokens.cues(first.start, first.end, _PATH_SLACK_TOKENS))
        return memo[first.start]

    def accepts(first: Piece, last: Piece, joined: str) -> Span | None:
        if claimed.overlaps(first.start, last.end):
            return None
        if not near(first) and len(joined) < _SSN_DIGITS:
            return None  # without a keyword only a phone, a card or an SSN can be accepted
        cues = tokens.cues(first.start, last.end) if near(first) else set()
        inside = pieces[bisect_left(starts, first.start) : bisect_right(starts, last.start)]
        found = _read_back_kind(joined, inside, cues)
        if found is None:
            if not _enough(_Cluster(first.start, last.end, joined), cues):
                return None
            found = (PiiType.NUMBER, Detector.CONTEXT)
        return Span(first.start, last.end, found[0], found[1])

    return [
        span
        for _, span in validated_paths(
            text,
            pieces,
            accepts,
            _anywhere,
            shape=_dictated,
            limit=_max_groups,
            stops=protected,
            may_skip=near,
        )
    ]


def _united(spans: Sequence[Span]) -> tuple[Span, ...]:
    """Overlapping spans become one; a validated kind wins over a plain `NUMBER`."""
    united: list[Span] = []
    for span in sorted(spans):
        if united and span.start < united[-1].end:
            last = united.pop()
            keep = span if last.type is PiiType.NUMBER else last
            united.append(Span(last.start, max(last.end, span.end), keep.type, keep.detector))
        else:
            united.append(span)
    return tuple(united)


def context_spans(
    text: str,
    claimed: Sequence[Span],
    leftovers: Sequence[DigitRun],
    protected: Sequence[Ranged] | None = None,
) -> tuple[Span, ...]:
    """Spans for the digit groups of the leftovers that a keyword makes PII.

    `claimed` are the spans other detectors own (validated numbers, e-mails); digits inside them
    are ignored and a cluster never reaches across one. `protected` are the booking spans of
    `voxrelay.pii.lang.en.temporal` (computed here if None): no digit inside one counts, no cluster
    or join crosses one.
    """
    folded = en_casefold(text)
    guard = protected_in(text) if protected is None else protected
    expiries = expiry_spans(text, folded, guard)
    tokens = _tokens(text, folded, claimed)
    pieces = pieces_of(text, folded, leftovers, claimed, guard)
    owned, booked = RangeIndex(claimed), RangeIndex(guard)
    plain = [*expiries, *glued_hour_spans(text, folded, leftovers, RangeIndex([*claimed, *guard]))]
    for cluster in _clusters(text, pieces, owned, booked):
        cues = tokens.cues(cluster.start, cluster.end)
        if _enough(cluster, cues) or len(cluster.digits) >= LONG_RUN_DIGITS:
            plain.append(_span(cluster, cues))
    return _united([*plain, *_relaxed(text, pieces, tokens, owned, guard)])
