"""The number context rule (pure): digits a validator rejected, next to a keyword, are PII.

A digit stretch no validator claimed is masked as `NUMBER` when it has seven or more digits and
one of the keywords `telefon|numara|cep|gsm|tc|kimlik|iban|kart|hesap` (a whole word, with its
Turkish suffixes: `kartım`, `numaranızı`; `kartal` is not one) stands within
`CONTEXT_BEFORE_TOKENS` tokens before it or `CONTEXT_AFTER_TOKENS` tokens after it. Tokens, not
characters, so a long filler does not make a number escape; a span another detector claimed counts
as one token, and a keyword inside such a span is gone, because that is what the masked text shows
(the masker runs to a fixed point, but the first pass should already see what the second will).
Seven is Claude's call: it masks some order numbers too and fails safe.

Numbers dictated in pieces (`beş yüz otuz iki yüz on iki. Evet. otuz dört elli altı`) leave several
short digit groups. Groups separated by at most three filler tokens are one cluster, judged as a
whole; the validators run on it too. A second, stricter join crosses up to three short words of any
kind (`532. Aldım. 212. Aldım. 34 56`) but only when the digits then form a valid phone, TCKN, IBAN
or card number (`voxrelay.pii.lang.tr.pieces`). Clock times, numeric dates, day lists before a
month and amounts before a currency word are never digits for this rule, so a booking phrase or a
price near a keyword is left alone. The same holds for everything inside a protected booking span
(`voxrelay.pii.lang.tr.temporal`: `saat 10, 11, 12`, `on dörtte`): those digits are not pieces,
and no cluster or read-back join crosses one.

The read-back join is the loosest rule, so it is the most bounded: only groups of 2 to 5 digits
(a hundred hour numbers in a row are not a phone), at most `MAX_JOINED_GROUPS` of them (an IBAN
after a `TR` may have `MAX_IBAN_GROUPS`), and a card only from groups of exactly 4 digits.
"""

import re
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

from voxrelay.pii.lang.tr.detect import DigitRun, classify_digits, iban_prefix_start, joins_digits
from voxrelay.pii.lang.tr.pieces import Piece, pieces_of, validated_paths
from voxrelay.pii.lang.tr.temporal import protected_in
from voxrelay.pii.model import Detector, PiiType, Ranged, Span, drop_covered, overlaps
from voxrelay.pii.text import tr_casefold

CONTEXT_MIN_DIGITS: Final = 7
CONTEXT_BEFORE_TOKENS: Final = 15
CONTEXT_AFTER_TOKENS: Final = 8
_PATH_SLACK_TOKENS: Final = 40
MAX_JOINED_GROUPS: Final = 6
MAX_IBAN_GROUPS: Final = 12
_MIN_GROUP_DIGITS: Final = 2
_MAX_GROUP_DIGITS: Final = 5
_CARD_GROUP_DIGITS: Final = 4

_NOT_LETTER_BEFORE = r"(?<![^\W\d_])(?<!\[)"
_NOT_LETTER_AFTER = r"(?![^\W\d_])"
_V4 = "[ıiuü]"
# Turkish suffixes a keyword may carry, in their order: plural, possessive, case, copula. A stem
# followed by anything else (`kartal`, `cephe`, `hesapladım`) is another word.
_SUFFIXES = (
    r"(?:l[ae]r)?"
    rf"(?:{_V4}?[mn](?:{_V4}z)?|s?{_V4})?"
    rf"(?:n?[dt][ae]n?|n?[yn]?[ae]|n?[yn]?{_V4}|{_V4}?n|l[ae])?"
    rf"(?:[dt]{_V4}r)?"
)
_STEMS = r"kimli[kğ]|kart|iban|hesa[pb]|telefon|numara|ce[pb]|gsm"
_KEYWORD_RE: Final = re.compile(
    _NOT_LETTER_BEFORE
    + rf"(?:(?:{_STEMS}){_SUFFIXES}{_NOT_LETTER_AFTER}"
    + rf"|(?:tc|te\s+ce){_NOT_LETTER_AFTER}|t\.c\.)"
)
_TOKEN_RE: Final = re.compile(r"\S+")


@dataclass(frozen=True)
class _Cluster:
    start: int
    end: int
    digits: str = field(repr=False)


def _joinable(
    text: str, before: Piece, after: Piece, claimed: Sequence[Span], protected: Sequence[Ranged]
) -> bool:
    return (
        joins_digits(text, before.end, after.start)
        and not any(span.start < after.start and before.end < span.end for span in claimed)
        and not overlaps(before.end, after.start, protected)
    )


def _clusters(
    text: str, pieces: Sequence[Piece], claimed: Sequence[Span], protected: Sequence[Ranged]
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
    keywords: list[int]  # character offsets of every keyword outside claimed spans

    def at(self, position: int) -> int:
        return bisect_right(self.starts, position) - 1

    def near(
        self,
        start: int,
        end: int,
        before: int = CONTEXT_BEFORE_TOKENS,
        after: int = CONTEXT_AFTER_TOKENS,
    ) -> bool:
        """A keyword inside `[start, end)`, shortly before it or shortly after it."""
        index = bisect_left(self.keywords, end)
        if index > 0:
            distance = self.at(start) - self.at(self.keywords[index - 1])
            if distance <= before:  # negative: the keyword is inside the range
                return True
        return (
            index < len(self.keywords) and self.at(self.keywords[index]) - self.at(end - 1) <= after
        )


def _tokens(text: str, folded: str, claimed: Sequence[Span]) -> _Tokens:
    starts = [match.start() for match in _TOKEN_RE.finditer(text)]
    keywords = [match.start() for match in _KEYWORD_RE.finditer(folded)]
    return _Tokens(
        drop_covered(starts, claimed, keep_start=True),
        drop_covered(keywords, claimed, keep_start=False),
    )


def _kind(digits: str, folded: str, start: int) -> tuple[int, PiiType, Detector] | None:
    """`(span start, kind, detector)` if a validator accepts `digits`; the start covers a `TR`."""
    prefix = iban_prefix_start(folded, start)
    found = classify_digits(digits, prefix is not None)
    if found is None:
        return None
    return (start if prefix is None else prefix), found[0], found[1]


def _span(cluster: _Cluster, folded: str) -> Span:
    found = _kind(cluster.digits, folded, cluster.start)
    if found is None:
        return Span(cluster.start, cluster.end, PiiType.NUMBER, Detector.CONTEXT)
    return Span(found[0], cluster.end, found[1], found[2])


def _dictated(piece: Piece) -> bool:
    """A group of the size people read out between read-back words (2 to 5 digits)."""
    return _MIN_GROUP_DIGITS <= len(piece.digits) <= _MAX_GROUP_DIGITS


def _relaxed(
    text: str,
    folded: str,
    pieces: Sequence[Piece],
    tokens: _Tokens,
    protected: Sequence[Ranged],
) -> list[Span]:
    """Valid phones, TCKNs, IBANs (and cards in groups of four) dictated across read-back words."""
    reach = _PATH_SLACK_TOKENS
    starts = [piece.start for piece in pieces]

    def candidate(piece: Piece) -> bool:
        return tokens.near(
            piece.start, piece.end, CONTEXT_BEFORE_TOKENS + reach, CONTEXT_AFTER_TOKENS + reach
        )

    def limit(first: Piece) -> int:
        has_prefix = iban_prefix_start(folded, first.start) is not None
        return MAX_IBAN_GROUPS if has_prefix else MAX_JOINED_GROUPS

    def four_digit_groups(first: Piece, last: Piece) -> bool:
        inside = pieces[bisect_left(starts, first.start) : bisect_right(starts, last.start)]
        return all(len(piece.digits) == _CARD_GROUP_DIGITS for piece in inside)

    def accepts(first: Piece, last: Piece, joined: str) -> Span | None:
        found = _kind(joined, folded, first.start)
        if found is None or not (
            tokens.near(first.start, last.end) or iban_prefix_start(folded, first.start) is not None
        ):
            return None
        if found[1] is PiiType.CARD and not four_digit_groups(first, last):
            return None
        return Span(found[0], last.end, found[1], found[2])

    return [
        span
        for _, span in validated_paths(
            text, pieces, accepts, candidate, shape=_dictated, limit=limit, stops=protected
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
    `voxrelay.pii.lang.tr.temporal` (computed here if None): no digit inside one counts, no cluster
    or join crosses one.
    """
    folded = tr_casefold(text)
    guard = protected_in(text) if protected is None else protected
    tokens = _tokens(text, folded, claimed)
    pieces = pieces_of(text, folded, leftovers, claimed, guard)
    plain = [
        _span(cluster, folded)
        for cluster in _clusters(text, pieces, claimed, guard)
        if len(cluster.digits) >= CONTEXT_MIN_DIGITS
        and (
            tokens.near(cluster.start, cluster.end)
            or iban_prefix_start(folded, cluster.start) is not None
        )
    ]
    return _united([*plain, *_relaxed(text, folded, pieces, tokens, guard)])
