"""The detection copy of a text and its map back to the original offsets (pure, language-free).

The copy folds the Unicode variants of the same text: any whitespace becomes a plain space, any
Unicode decimal digit its ASCII digit, and every format character (Unicode category `Cf`:
zero-width, direction marks, soft hyphen, word joiner, ...) is dropped. A language pack adds its
own word edits on top (number words as digits, see `voxrelay.pii.lang.tr.numbers`); this module
applies them and keeps the offsets, so callers map every span back to raw text.
"""

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Final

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


@dataclass(frozen=True)
class Edit:
    """Folded `[start, end)` becomes `digits`; it came from raw `[raw_start, raw_end)`."""

    start: int
    end: int
    digits: str
    raw_start: int
    raw_end: int


# A pack's word edits: given the folded text and a map from folded to raw positions, the edits it
# wants (non-overlapping, in any order).
WordEdits = Callable[[str, Callable[[int], int]], list[Edit]]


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


def _edits(base: str, dropped: list[int], word_edits: WordEdits | None) -> list[Edit]:
    """The pack's word edits (if any) and the dropped characters as edits of `base`, in order."""
    bases = [raw - index for index, raw in enumerate(dropped)]  # base position of each drop

    def raw_index(position: int) -> int:
        return position + bisect_right(bases, position)

    edits = word_edits(base, raw_index) if word_edits is not None else []
    for position, raw in zip(bases, dropped, strict=True):
        if not any(e.start < position < e.end for e in edits):  # a group swallows its own
            edits.append(Edit(position, position, "", raw, raw + 1))
    return sorted(edits, key=lambda edit: (edit.start, edit.end))


def normalize_with(text: str, word_edits: WordEdits | None) -> Normalized:
    """The folded copy of `text` with the pack's `word_edits` applied; keeps offsets for `to_raw`.

    `word_edits=None` only folds the Unicode variants.
    """
    base, dropped = fold_text(text)
    pieces: list[str] = []
    replacements: list[Replacement] = []
    position = 0
    norm_len = 0
    for edit in _edits(base, dropped, word_edits):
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
