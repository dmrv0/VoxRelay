"""English number words to digits, with a map back to the original offsets (pure).

The normalized copy exists only to find digit runs; callers map every span back to raw text.
Besides number words the copy folds the Unicode variants of the same text (whitespace, Unicode
digits, format characters; see `voxrelay.pii.normalize`, which also keeps the offsets). Words are
matched in any case.

- `zero` (`nought`) to `nineteen`, the tens, and compounds written with a space or a hyphen
  (`twenty three`, `twenty-three` are `23`).
- Amounts with `hundred`, `thousand`, `million` are one number (`twelve thousand five hundred` is
  `12500`, `a hundred` is `100`, `two hundred and fifty` is `250`); `and` only joins right after
  a scale word. A digit group followed by a scale word is one amount too (`12 thousand` is
  `12000`), so it is never read as several digit groups.
- `oh` and `o` are `0` only next to another number word or digit, across a space or a hyphen
  (`five oh two`); a lone `Oh,` is an interjection, and `o'clock` / `o clock` never hold a zero.
- `double X` and `triple X` (X a unit word, `oh` or one digit) are `XX` and `XXX`.
- Consecutive units stay separate digit groups (`five five five` is `5 5 5`), so a dictated
  number forms one run of groups exactly like the Turkish copy. A unit never joins a following
  tens word or teen, so year-style speech stays in groups too (`nineteen eighty five` is
  `19 85`); detection reads runs of groups, so both a dictated phone (`nine one seven` is
  `9 1 7`) and a spoken year keep their digits contiguous.

Every regex is bounded or anchored at a token, so a long text costs linear time; nothing is cached.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

from voxrelay.pii.normalize import Edit, Normalized, normalize_with
from voxrelay.pii.text import en_casefold

_UNIT_WORDS: Final = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)
_TEEN_WORDS: Final = (
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS_WORDS: Final = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
NUMBER_WORDS: Final[Mapping[str, int]] = {
    **{word: value for value, word in enumerate(_UNIT_WORDS)},
    "nought": 0,
    **{word: 10 + value for value, word in enumerate(_TEEN_WORDS)},
    **{word: 20 + 10 * value for value, word in enumerate(_TENS_WORDS)},
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
}

_TEN: Final = 10
_TWENTY: Final = 20
_HUNDRED: Final = 100
_THOUSAND: Final = 1000
_MILLION: Final = 1_000_000
_ZERO_WORDS: Final = frozenset({"oh", "o"})
_REPEATS: Final[Mapping[str, int]] = {"double": 2, "triple": 3}
_ARTICLES: Final = frozenset({"a", "an"})
_TOKEN_RE: Final = re.compile(r"[0-9]+|[^\W\d_]+(?:['\u2019][^\W\d_]+)*")
_JOIN_RE: Final = re.compile(r"\s+|-")
_AMOUNT_RE: Final = re.compile(
    r"(?<![\d.,])(\d{1,3})\s+(million|thousand|hundred)(?![^\W\d_])"
    r"(?:\s+(?:and\s+)?(\d{1,3})(?![\d.,:]))?"
)


def is_number_word(token: str) -> bool:
    """True if `token` (any case) is one number word; `oh`, `o` and `double` depend on context."""
    return en_casefold(token) in NUMBER_WORDS


@dataclass(frozen=True)
class _Token:
    """A word or digit group of the folded copy; `joined` if only a space or a hyphen precedes."""

    start: int
    end: int
    word: str = field(repr=False)
    joined: bool


class _Group:
    """A number being assembled from consecutive words (mutable, private)."""

    def __init__(self, start: int, end: int) -> None:
        self.start = start
        self.end = end
        self.millions = 0
        self.thousands = 0
        self.below = 0
        self.has_unit = self.has_ten = self.has_hundred = False
        self.has_thousand = self.has_million = False

    @property
    def value(self) -> int:
        return self.millions + self.thousands + self.below

    @property
    def after_scale(self) -> bool:
        """A scale word was the last thing added (`five hundred`): `and` may follow."""
        scaled = self.has_hundred or self.has_thousand or self.has_million
        return scaled and not (self.has_unit or self.has_ten)

    def add(self, word_value: int) -> bool:
        """Fold one word in; False if it must start a new group instead."""
        if word_value >= _HUNDRED:
            return self._add_scale(word_value)
        if self.has_unit or (word_value >= _TEN and self.has_ten):
            return False
        self.has_unit = word_value < _TWENTY
        self.has_ten = self.has_ten or word_value >= _TEN
        self.below += word_value
        return True

    def _add_scale(self, scale: int) -> bool:
        if scale == _HUNDRED:
            if self.has_hundred:
                return False
            self.below = max(self.below, 1) * _HUNDRED
            self.has_hundred = True
        elif scale == _THOUSAND:
            if self.has_thousand:
                return False
            self.thousands = max(self.below, 1) * _THOUSAND
            self.below = 0
            self.has_hundred = False
            self.has_thousand = True
        else:
            if self.has_million or self.has_thousand:
                return False
            self.millions = max(self.below, 1) * _MILLION
            self.below = 0
            self.has_hundred = False
            self.has_million = True
        self.has_unit = self.has_ten = False
        return True


def _tokens(folded: str) -> list[_Token]:
    tokens: list[_Token] = []
    previous_end = -1
    for match in _TOKEN_RE.finditer(folded):
        joined = previous_end >= 0 and _JOIN_RE.fullmatch(folded, previous_end, match.start())
        tokens.append(_Token(match.start(), match.end(), match.group(), bool(joined)))
        previous_end = match.end()
    return tokens


def _unit_digit(token: _Token) -> str | None:
    """The digit a unit word, `oh`/`o` or a one-digit group stands for after `double`."""
    if token.word in _ZERO_WORDS:
        return "0"
    value = NUMBER_WORDS.get(token.word)
    if value is not None and value < _TEN:
        return str(value)
    return token.word if len(token.word) == 1 and token.word.isdigit() else None


def _repeats(tokens: Sequence[_Token]) -> dict[int, str]:
    """Index of each `double`/`triple` that takes the next token, to the digits it stands for."""
    repeats: dict[int, str] = {}
    for index, token in enumerate(tokens[:-1]):
        count = _REPEATS.get(token.word)
        following = tokens[index + 1]
        digit = _unit_digit(following) if count is not None and following.joined else None
        if count is not None and digit is not None:
            repeats[index] = digit * count
    return repeats


def _is_oh(tokens: Sequence[_Token], index: int, taken: set[int]) -> bool:
    """`oh`/`o` that no `double` took and that is not the `o` of `o clock`."""
    if tokens[index].word not in _ZERO_WORDS or index in taken:
        return False
    following = tokens[index + 1] if index + 1 < len(tokens) else None
    return following is None or not (following.joined and following.word == "clock")


def _zeros(tokens: Sequence[_Token], repeats: Mapping[int, str]) -> set[int]:
    """Indices of the `oh`/`o` tokens that are zeros: a run of them next to a number."""
    taken = {index + 1 for index in repeats}

    def numberish(index: int) -> bool:
        word = tokens[index].word
        return word in NUMBER_WORDS or word.isdigit() or index in repeats or index in taken

    zeros: set[int] = set()
    index = 0
    while index < len(tokens):
        if not _is_oh(tokens, index, taken):
            index += 1
            continue
        last = index
        while (
            last + 1 < len(tokens) and tokens[last + 1].joined and _is_oh(tokens, last + 1, taken)
        ):
            last += 1
        before = tokens[index].joined and index > 0 and numberish(index - 1)
        after = last + 1 < len(tokens) and tokens[last + 1].joined and numberish(last + 1)
        if before or after:
            zeros.update(range(index, last + 1))
        index = last + 1
    return zeros


class _Walk:
    """Number groups and repeats assembled token by token (mutable, private)."""

    def __init__(self, tokens: Sequence[_Token]) -> None:
        self.tokens = tokens
        self.repeats = _repeats(tokens)
        self.zeros = _zeros(tokens, self.repeats)
        self.groups: list[_Group] = []
        self.spans: list[tuple[int, int, str]] = []
        self.current: _Group | None = None
        self.carry = False  # an `and` after a scale word: the next word joins the group

    def value(self, index: int) -> int | None:
        """The number the token at `index` (an existing one) stands for, or None."""
        if index in self.zeros:
            return 0
        return NUMBER_WORDS.get(self.tokens[index].word)

    def step(self, index: int) -> int:
        """Take the token at `index`; the index of the next token to take."""
        token = self.tokens[index]
        repeated = self.repeats.get(index)
        value = self.value(index)
        following = self.value(index + 1) if self._joined(index + 1) else None
        carry, self.carry = self.carry, False
        if repeated is not None:
            self.spans.append((token.start, self.tokens[index + 1].end, repeated))
            self.current = None
            return index + 2
        if value is not None:
            run = self._digit_run_after_scale(index, value)
            self.feed(value, token, adjacent=carry or (token.joined and not run))
        elif token.word in _ARTICLES and following is not None and following >= _HUNDRED:
            self.feed(1, token, adjacent=False)
        elif token.word == "and" and token.joined and self._joins_and(following):
            self.carry = True
        else:
            self.current = None
        return index + 1

    def _digit_run_after_scale(self, index: int, value: int) -> bool:
        """True if the words after a scale word go on digit by digit (`eight hundred five five`).

        The toll-free `one eight hundred five five five` is `1 800 5 5 5`, not `1 805 5 5`: the
        words after `hundred` join it only when they end the number (`five hundred twenty three`).
        """
        current = self.current
        if current is None or not current.after_scale or value >= _HUNDRED:
            return False
        last = index
        unit = self.value(index + 1) if self._joined(index + 1) else None
        if value >= _TWENTY and unit is not None and 0 < unit < _TEN:
            last = index + 1
        after = last + 1
        if not self._joined(after):
            return False
        following = self.value(after)
        return after in self.repeats or (following is not None and following < _HUNDRED)

    def _joined(self, index: int) -> bool:
        return index < len(self.tokens) and self.tokens[index].joined

    def _joins_and(self, following: int | None) -> bool:
        current = self.current
        return (
            current is not None
            and current.after_scale
            and following is not None
            and (0 < following < _HUNDRED)
        )

    def feed(self, value: int, token: _Token, *, adjacent: bool) -> None:
        if value == 0:
            self.groups.append(_Group(token.start, token.end))
            self.current = None
            return
        if self.current is not None and adjacent and self.current.add(value):
            self.current.end = token.end
            return
        self.current = _Group(token.start, token.end)
        self.current.add(value)
        self.groups.append(self.current)

    def edits(self, raw_index: Callable[[int], int]) -> list[Edit]:
        spans = [*((g.start, g.end, str(g.value)) for g in self.groups), *self.spans]
        return [Edit(a, b, digits, raw_index(a), raw_index(b - 1) + 1) for a, b, digits in spans]


def _amount_edits(folded: str, raw_index: Callable[[int], int]) -> list[Edit]:
    """`12 thousand 500` as one edit (`12500`): a digit group scaled by the word that follows it."""
    edits: list[Edit] = []
    for match in _AMOUNT_RE.finditer(folded):
        unit = NUMBER_WORDS[match.group(2)]
        value = int(match.group(1)) * unit
        end = match.end(2)
        if match.group(3) is not None and unit >= _THOUSAND:
            value += int(match.group(3))
            end = match.end()
        edits.append(
            Edit(match.start(), end, str(value), raw_index(match.start()), raw_index(end - 1) + 1)
        )
    return edits


def _word_edits(base: str, raw_index: Callable[[int], int]) -> list[Edit]:
    """Amounts, number groups and repeats as edits of `base`; one overlapping an amount is out."""
    folded = en_casefold(base)
    amounts = _amount_edits(folded, raw_index)
    walk = _Walk(_tokens(folded))
    index = 0
    while index < len(walk.tokens):
        index = walk.step(index)
    words = [
        edit
        for edit in walk.edits(raw_index)
        if not any(a.start < edit.end and edit.start < a.end for a in amounts)
    ]
    return words + amounts


def normalize_numbers(text: str, *, words: bool = True) -> Normalized:
    """Rewrite number words as digits (and fold Unicode variants); keep offsets for `to_raw`.

    `words=False` only folds the Unicode variants and leaves number words as they are.
    """
    return normalize_with(text, _word_edits if words else None)
