"""Turkish number words to digits, with a map back to the original offsets (pure).

The normalized copy exists only to find digit runs; callers map every span back to raw text.
Besides number words the copy folds the Unicode variants of the same text: any whitespace becomes
a plain space, any Unicode decimal digit its ASCII digit, and every format character (Unicode
category `Cf`: zero-width, direction marks, soft hyphen, word joiner, ...) is dropped. Number words
are matched without regard to case or diacritics (`sifir bes`) and a token made only of number
words (`beşyüzotuziki`) is split into them. A digit group followed by `bin`, `milyon` or `yüz`
(`12 bin 500`) is one amount (`12500`), so it is never read as several digit groups.
"""

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Final

from voxrelay.pii.text import ascii_fold

NUMBER_WORDS: Final[Mapping[str, int]] = {
    "sıfır": 0,
    "bir": 1,
    "iki": 2,
    "üç": 3,
    "dört": 4,
    "beş": 5,
    "altı": 6,
    "yedi": 7,
    "sekiz": 8,
    "dokuz": 9,
    "on": 10,
    "yirmi": 20,
    "otuz": 30,
    "kırk": 40,
    "elli": 50,
    "altmış": 60,
    "yetmiş": 70,
    "seksen": 80,
    "doksan": 90,
    "yüz": 100,
    "bin": 1000,
}

_TEN: Final = 10
_HUNDRED: Final = 100
_THOUSAND: Final = 1000
_LOOKUP: Final[Mapping[str, int]] = {
    ascii_fold(word): value for word, value in NUMBER_WORDS.items()
}
# A unit or tens word with a case suffix (`ikiden`, `dörtten`, `yirmiye`), read as the number word
# when it follows another one: the last group of a dictated number often carries one.
_SUFFIXABLE: Final = sorted(
    (word for word, value in _LOOKUP.items() if value < _HUNDRED), key=len, reverse=True
)
_STEM_SUFFIX_RE: Final = re.compile(r"(?:[dt][ae]n?|[yn]?[ae])")
_DIGIT_BEFORE_RE: Final = re.compile(r"\d[\s,.\-]{0,2}\Z")
_MAX_JOINED: Final = 48
_LONGEST: Final = max(len(word) for word in _LOOKUP)
_WORD_RE: Final = re.compile(r"[^\W\d_]+")
# Every character of Unicode category `Cf` (Unicode 15.0, Python 3.12); a test compares the class
# with `unicodedata` so a newer interpreter fails loudly instead of silently missing one.
_CF_RANGES: Final = (
    "\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2\u180e\u200b-\u200f"
    "\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff\ufff9-\ufffb\U000110bd\U000110cd"
    "\U00013430-\U0001343f\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001"
    "\U000e0020-\U000e007f"
)
CF_CHARS: Final = "".join(
    chr(code)
    for first, last in re.findall(r"(.)(?:-(.))?", _CF_RANGES)
    for code in range(ord(first), ord(last or first) + 1)
)
_CF_SET: Final = frozenset(CF_CHARS)
_ODD_RE: Final = re.compile(rf"[{_CF_RANGES}]|[^\S ]|(?![0-9])\d")
_AMOUNT_RE: Final = re.compile(
    r"(?<![\d.,])(\d{1,3})\s+(milyon|bin|yuz)(?![^\W\d_])(?:\s+(\d{1,3})(?![\d.,:]))?"
)
_AMOUNT_UNITS: Final = {"milyon": 1_000_000, "bin": 1000, "yuz": 100}


def is_number_word(token: str) -> bool:
    """True if `token` (any case, with or without diacritics) is one number word."""
    return ascii_fold(token) in _LOOKUP


@dataclass(frozen=True)
class Replacement:
    """An edit: normalized `[norm_start, norm_end)` came from raw `[raw_start, raw_end)`.

    A number group has a digit string on the normalized side; a dropped character has an empty
    normalized range.
    """

    norm_start: int
    norm_end: int
    raw_start: int
    raw_end: int


@dataclass(frozen=True)
class Normalized:
    raw: str = field(repr=False)
    text: str = field(repr=False)
    replacements: tuple[Replacement, ...]

    @cached_property
    def _ends(self) -> list[int]:
        return [rep.norm_end for rep in self.replacements]

    @cached_property
    def _shifts(self) -> list[int]:
        """`_shifts[i]` is how far the first `i` edits moved the text (raw minus normalized)."""
        shifts = [0]
        for rep in self.replacements:
            shifts.append(
                shifts[-1] + (rep.raw_end - rep.raw_start) - (rep.norm_end - rep.norm_start)
            )
        return shifts

    def to_raw(self, start: int, end: int) -> tuple[int, int]:
        """Map a normalized `[start, end)` back to the raw text."""
        if not 0 <= start <= end <= len(self.text):
            raise ValueError("invalid range")
        return self._map(start, is_end=False), self._map(end, is_end=True)

    def _map(self, pos: int, *, is_end: bool) -> int:
        index = bisect_right(self._ends, pos)
        if index < len(self.replacements) and self.replacements[index].norm_start < pos:
            rep = self.replacements[index]
            return rep.raw_end if is_end else rep.raw_start
        return pos + self._shifts[index]


class _Group:
    """A number being assembled from consecutive words (mutable, private)."""

    def __init__(self, start: int, end: int) -> None:
        self.start = start
        self.end = end
        self.below = 0
        self.thousands = 0
        self.has_unit = False
        self.has_ten = False
        self.has_hundred = False
        self.has_thousand = False

    @property
    def value(self) -> int:
        return self.thousands + self.below

    def add(self, word_value: int) -> bool:
        """Fold one word in; False if it must start a new group instead."""
        if word_value == _THOUSAND:
            return self._add_thousand()
        if word_value == _HUNDRED:
            return self._add_hundred()
        if word_value >= _TEN:
            return self._add_ten(word_value)
        return self._add_unit(word_value)

    def _add_unit(self, value: int) -> bool:
        if self.has_unit:
            return False
        self.has_unit = True
        self.below += value
        return True

    def _add_ten(self, value: int) -> bool:
        if self.has_ten or self.has_unit:
            return False
        self.has_ten = True
        self.below += value
        return True

    def _add_hundred(self) -> bool:
        if self.has_ten or self.has_hundred:
            return False
        self.below = max(self.below, 1) * _HUNDRED
        self.has_unit = False
        self.has_hundred = True
        return True

    def _add_thousand(self) -> bool:
        if self.has_thousand:
            return False
        self.thousands = max(self.below, 1) * _THOUSAND
        self.below = 0
        self.has_unit = self.has_ten = self.has_hundred = False
        self.has_thousand = True
        return True


def _split_joined(token: str) -> list[tuple[int, int]] | None:
    """Cut `token` into number words with the fewest parts as `(start, end)`; None if it can't."""
    size = len(token)
    fewest = [0] + [size + 1] * size  # fewest[i]: parts that cover token[:i]
    came = [0] * (size + 1)
    for end in range(1, size + 1):
        for start in range(max(0, end - _LONGEST), end):
            if token[start:end] in _LOOKUP and fewest[start] + 1 < fewest[end]:
                fewest[end] = fewest[start] + 1
                came[end] = start
    if fewest[size] > size:
        return None
    parts: list[tuple[int, int]] = []
    end = size
    while end > 0:
        parts.append((came[end], end))
        end = came[end]
    return parts[::-1]


def _word_parts(token: str, offset: int) -> list[tuple[int, int, int]] | None:
    """`(value, start, end)` of each number word in the folded `token`, or None if it has none."""
    if token in _LOOKUP:
        return [(_LOOKUP[token], offset, offset + len(token))]
    if len(token) > _MAX_JOINED:
        return None
    pieces = _split_joined(token)
    if pieces is None:
        return None
    return [(_LOOKUP[token[a:b]], offset + a, offset + b) for a, b in pieces]


def _suffixed_part(token: str, offset: int) -> tuple[int, int, int] | None:
    """`(value, start, end)` of the number word stem of `token` if it is stem plus a case suffix."""
    for stem in _SUFFIXABLE:
        if token.startswith(stem) and _STEM_SUFFIX_RE.fullmatch(token[len(stem) :]):
            return _LOOKUP[stem], offset, offset + len(stem)
    return None


def _feed(
    groups: list[_Group],
    current: _Group | None,
    part: tuple[int, int, int],
    *,
    adjacent: bool,
) -> _Group | None:
    value, start, end = part
    if value == 0:
        groups.append(_Group(start, end))
        return None
    if current is not None and adjacent and current.add(value):
        current.end = end
        return current
    fresh = _Group(start, end)
    fresh.add(value)
    groups.append(fresh)
    return fresh


def _after_digits(folded: str, position: int) -> bool:
    """True if a digit group stands right before `position` (`100 000 004 elliden`)."""
    return _DIGIT_BEFORE_RE.search(folded, max(0, position - 3), position) is not None


def _groups(folded: str) -> list[_Group]:
    groups: list[_Group] = []
    current: _Group | None = None
    after_number = False  # the last word was a number word (a zero ends a group but not this)
    prev_end = 0
    for match in _WORD_RE.finditer(folded):
        parts = _word_parts(match.group(), match.start())
        adjacent = folded[prev_end : match.start()].isspace()
        if parts is None:
            written = after_number or _after_digits(folded, match.start())
            suffixed = _suffixed_part(match.group(), match.start()) if written else None
            if suffixed is not None:
                _feed(groups, current, suffixed, adjacent=adjacent)
                prev_end = match.end()
            current = None
            after_number = False
            continue
        for part in parts:
            current = _feed(groups, current, part, adjacent=adjacent)
            adjacent = True
        after_number = True
        prev_end = match.end()
    return groups


def fold_text(text: str) -> tuple[str, list[int]]:
    """`text` with whitespace, digits and zero-width characters folded; plus the dropped indices.

    Everything but the dropped characters keeps its length, so the result differs from `text`
    only where the second item (raw indices of removed zero-width characters) says so.
    """
    pieces: list[str] = []
    dropped: list[int] = []
    position = 0
    for match in _ODD_RE.finditer(text):
        pieces.append(text[position : match.start()])
        char = match.group()
        if char in _CF_SET:
            dropped.append(match.start())
        elif char.isdecimal():
            pieces.append(str(unicodedata.decimal(char)))
        else:
            pieces.append(" ")
        position = match.end()
    pieces.append(text[position:])
    return "".join(pieces), dropped


@dataclass(frozen=True)
class _Edit:
    start: int
    end: int
    digits: str
    raw_start: int
    raw_end: int


def _amount_edits(base: str, raw_index: Callable[[int], int]) -> list[_Edit]:
    """`12 bin 500` as one edit (`12500`): a digit group scaled by the word that follows it."""
    edits: list[_Edit] = []
    for match in _AMOUNT_RE.finditer(ascii_fold(base)):
        unit = _AMOUNT_UNITS[match.group(2)]
        value = int(match.group(1)) * unit
        end = match.end(2)
        if match.group(3) is not None and unit >= _THOUSAND:
            value += int(match.group(3))
            end = match.end()
        edits.append(
            _Edit(match.start(), end, str(value), raw_index(match.start()), raw_index(end - 1) + 1)
        )
    return edits


def _edits(base: str, dropped: list[int], *, words: bool) -> list[_Edit]:
    """Number groups (if `words`) and dropped characters as edits of `base`, in order."""
    bases = [raw - index for index, raw in enumerate(dropped)]  # base position of each drop

    def raw_index(position: int) -> int:
        return position + bisect_right(bases, position)

    amounts = _amount_edits(base, raw_index) if words else []
    groups = [
        group
        for group in (_groups(ascii_fold(base)) if words else [])
        if not any(a.start <= group.start < a.end for a in amounts)
    ]
    edits = [
        _Edit(g.start, g.end, str(g.value), raw_index(g.start), raw_index(g.end - 1) + 1)
        for g in groups
    ]
    edits += amounts
    for position, raw in zip(bases, dropped, strict=True):
        if not any(e.start < position < e.end for e in edits):  # a group swallows its own
            edits.append(_Edit(position, position, "", raw, raw + 1))
    return sorted(edits, key=lambda edit: (edit.start, edit.end))


def normalize_numbers(text: str, *, words: bool = True) -> Normalized:
    """Rewrite number words as digits (and fold Unicode variants); keep offsets for `to_raw`.

    `words=False` only folds the Unicode variants and leaves number words as they are.
    """
    base, dropped = fold_text(text)
    pieces: list[str] = []
    replacements: list[Replacement] = []
    position = 0
    norm_len = 0
    for edit in _edits(base, dropped, words=words):
        pieces.append(base[position : edit.start])
        norm_len += edit.start - position
        replacements.append(
            Replacement(norm_len, norm_len + len(edit.digits), edit.raw_start, edit.raw_end)
        )
        pieces.append(edit.digits)
        norm_len += len(edit.digits)
        position = edit.end
    pieces.append(base[position:])
    return Normalized(text, "".join(pieces), tuple(replacements))
