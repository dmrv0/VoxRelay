"""Digit groups the context rule may use, with the shapes that are never PII taken out (pure).

The validators and the context rule work on the digit groups of the detection copy (see
`voxrelay.pii.lang.tr.numbers`). This module turns the stretches no validator claimed into
`Piece`s, one per digit group in raw offsets, and drops what is a booking or a price rather than a
number:

- clock times (`14.00`, `14:30`) and numeric dates (`05.03.2027`, `11 3 2027`);
- a stretch followed by a month name (`10, 11, 12, 13 Kasım`: day numbers);
- a stretch followed by a currency word (`12 bin 500 lira`, `1250000 TL`).

It also finds the digits of a number that someone dictated with read-back words in between
(`532. Aldım. 212. Aldım. 34 56`): `validated_paths` walks the pieces across short gaps, skipping a
piece that is only a spoken word (`Bir saniye`), and keeps a path only if its digits are a valid
phone, TCKN, IBAN or card number. Nothing else is ever joined across words. The caller bounds a
walk: which pieces may be in it (`shape`), how many (`limit`), and the protected booking spans it
may never cross (`stops`, see `voxrelay.pii.lang.tr.temporal`).

Pieces inside a protected span are not pieces: a booking time is never digits for a context rule.
"""

import re
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Final

from voxrelay.pii.lang.tr.detect import DigitRun
from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.model import Ranged, Span, cut_around, overlaps

_GROUP_RE: Final = re.compile(r"[0-9]+")
_TIME_RE: Final = re.compile(r"(?<![\d.:])(?:[01]?\d|2[0-3])[.:][0-5]\d(?!\d)")
_DATE_RE: Final = re.compile(
    r"\d{1,2}([./-])\d{1,2}\1\d{2,4}"
    r"|(?:0?[1-9]|[12]\d|3[01]) (?:0?[1-9]|1[0-2]) (?:19|20)\d{2}"
)
_MONTHS: Final = "ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık"
_DAY_OR_PRICE_RE: Final = re.compile(
    rf"\s*(?:(?:{_MONTHS})|(?:lira|tl|kuruş|dolar|euro|avro)(?![^\W\d_]))"
)
_MAX_GAP_WORDS: Final = 3
_MAX_GAP_WORD_CHARS: Final = 12
_MAX_PATH_PIECES: Final = 12
_MAX_PATH_SKIPS: Final = 6
_MAX_PATH_DIGITS: Final = 24


@dataclass(frozen=True)
class Piece:
    """One digit group in raw offsets; the digits never show in the repr."""

    start: int
    end: int
    digits: str = field(repr=False)


def _stretch_pieces(text: str, start: int, end: int) -> list[Piece]:
    norm = normalize_numbers(text[start:end])
    pieces: list[Piece] = []
    for group in _GROUP_RE.finditer(norm.text):
        first, last = norm.to_raw(group.start(), group.end())
        pieces.append(Piece(start + first, start + last, group.group()))
    return pieces


def _is_booking_or_price(folded: str, text: str, pieces: Sequence[Piece]) -> bool:
    first, last = pieces[0], pieces[-1]
    return (
        _DATE_RE.fullmatch(text, first.start, last.end) is not None
        or _DAY_OR_PRICE_RE.match(folded, last.end) is not None
    )


def _outside_time(
    text: str, pieces: Sequence[Piece], times: Sequence[tuple[int, int]]
) -> list[Piece]:
    """`pieces` minus those inside a clock time (`times` are its sorted `(start, end)` ranges)."""
    starts = [start for start, _ in times]

    def in_time(piece: Piece) -> bool:
        index = bisect_right(starts, piece.start) - 1
        return index >= 0 and piece.end <= times[index][1]

    return [
        piece
        for piece in pieces
        if not in_time(piece)
        and text[piece.start - 1 : piece.start] != ":"
        and text[piece.end : piece.end + 1] != ":"
    ]


def pieces_of(
    text: str,
    folded: str,
    leftovers: Sequence[DigitRun],
    claimed: Sequence[Span],
    protected: Sequence[Ranged] = (),
) -> list[Piece]:
    """The digit groups of the leftover stretches, outside `claimed` and the protected booking
    spans, minus times, dates, prices.

    A stretch can reach into an e-mail or a validated number; it is cut around those first.
    """
    found: list[Piece] = []
    times = [(match.start(), match.end()) for match in _TIME_RE.finditer(text)]
    for run in leftovers:
        for start, end in cut_around(run.start, run.end, claimed):
            stretch = _stretch_pieces(text, start, end)
            if stretch and not _is_booking_or_price(folded, text, stretch):
                found.extend(
                    piece
                    for piece in _outside_time(text, stretch, times)
                    if not overlaps(piece.start, piece.end, protected)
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


def _spoken(text: str, piece: Piece) -> bool:
    """A piece that is one spoken number word (`Bir` of `Bir saniye`), skippable in a path."""
    raw = text[piece.start : piece.end]
    return raw.isalpha() and len(raw) <= _MAX_GAP_WORD_CHARS


@dataclass(frozen=True)
class _Rules:
    shape: Callable[[Piece], bool]
    limit: Callable[[Piece], int]
    stops: Sequence[Ranged]


def _any_piece(_piece: Piece) -> bool:
    return True


def _default_limit(_piece: Piece) -> int:
    return _MAX_PATH_PIECES


def _paths(
    text: str,
    pieces: Sequence[Piece],
    first: int,
    rules: _Rules,
) -> Iterator[tuple[int, ...]]:
    """Every path of piece indices that starts at `first` and crosses only short gaps."""
    stack: list[tuple[tuple[int, ...], int, int]] = [((first,), len(pieces[first].digits), 0)]
    limit = rules.limit(pieces[first])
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
            if step == 2:  # noqa: PLR2004
                if skips >= _MAX_PATH_SKIPS or not _spoken(text, pieces[last + 1]):
                    break
            grown = size + len(pieces[target].digits)
            if (
                grown <= _MAX_PATH_DIGITS
                and rules.shape(pieces[target])
                and short_gap(text, pieces[last].end, pieces[target].start)
                and not overlaps(pieces[last].end, pieces[target].start, rules.stops)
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
) -> list[tuple[tuple[int, ...], T]]:
    """Paths (piece indices, interior skips left out) that `accepts`, with its answer; longest wins.

    `candidates(piece)` pre-selects the pieces worth starting from (a keyword is near); `accepts`
    gets the first and the last piece and the joined digits and answers None to refuse. Paths do
    not overlap. `shape(piece)` says which pieces a path may hold (a skipped spoken piece is
    exempt), `limit(first)` is the most pieces a path from `first` may have and a path never
    crosses a range of `stops`.
    """
    rules = _Rules(shape, limit, stops)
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
