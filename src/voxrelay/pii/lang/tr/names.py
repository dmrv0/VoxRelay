"""Person names: patterns, filtering of LLM output and every occurrence in a text (pure).

Names are masked part by part (`Zeynep Kaya` gives `[NAME] [NAME]`), at every occurrence, with a
Turkish-aware casefold that also ignores diacritics (`Ayse` finds `Ayşe`; the fold keeps lengths,
so offsets stay valid). An occurrence starts at a word start and ends at a non-letter or the end
of the text, so an apostrophe suffix stays (`Ahmet'in`); an inflection without an apostrophe is not
matched. A name occurrence overlapping an excluded (deterministic) span is dropped.

Patterns come in two strengths. `adım`/`ismim`/`sayın`/`bay`/`bayan` before a name and `Bey`/`Hanım`
after it are strong: the name is masked wherever it occurs. `ben X` is weak: any capitalised word
follows `ben` (`Ben Saat ...`), so only that one occurrence is masked, unless a strong pattern or
the LLM also named X. `ben X'dan` and `ben X'da` (a place) never match.

A calendar word the LLM names (`Kasım`, `Cuma`) is a name only next to a title (`Sayın Kasım`,
`Cuma Bey`) or next to another masked name part (`Kasım Yılmaz`); everywhere else it is a date and
stays. Names are matched on the detection copy of the text (digits, whitespace and every format
character such as zero-width joiners folded, see `voxrelay.pii.normalize`) and mapped back to raw
offsets.

Every regex here is bounded or anchored at a word start: a 100,000-letter token costs linear time.
"""

import re
from collections.abc import Callable, Iterable, Sequence
from typing import Final

from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.model import Detector, Patterns, PiiType, Span, WeakHit
from voxrelay.pii.normalize import CF_CHARS, Normalized
from voxrelay.pii.text import ascii_fold, tr_casefold

HONORIFICS: Final[frozenset[str]] = frozenset(
    {"bey", "hanım", "beyefendi", "hanımefendi", "bay", "bayan", "sayın"}
)
_WEEKDAYS: Final = ("pazartesi", "salı", "çarşamba", "perşembe", "cuma", "cumartesi", "pazar")
_MONTHS: Final = (
    "ocak",
    "şubat",
    "mart",
    "nisan",
    "mayıs",
    "haziran",
    "temmuz",
    "ağustos",
    "eylül",
    "ekim",
    "kasım",
    "aralık",
)
NOT_NAMES: Final[frozenset[str]] = frozenset({*_WEEKDAYS, *_MONTHS, "bugün", "yarın", *HONORIFICS})
_NOT_NAMES_FOLDED: Final = frozenset(ascii_fold(word) for word in NOT_NAMES)
_CALENDAR_FOLDED: Final = frozenset(ascii_fold(word) for word in NOT_NAMES - HONORIFICS)

_WORD = r"([^\W\d_]{2,})"
_TWO = rf"{_WORD}(?:\s+{_WORD})?"
_STRONG: Final = (
    re.compile(rf"\b(?:ad[ıi]m|ismim)\s+{_TWO}"),
    re.compile(rf"\b(?:say[ıi]n|bayan|bay)\s+{_TWO}"),
    re.compile(rf"(?<![^\W\d_]){_WORD}\s+(?:han[ıi]mefendi|han[ıi]m|beyefendi|bey)\b"),
)
_WEAK: Final = re.compile(rf"\bben\s+{_TWO}")
_APOSTROPHES: Final = "'\u2019\u02bc\u00b4`"
_APOSTROPHE_RE: Final = re.compile(f"[{_APOSTROPHES}]")
_PLACE_SUFFIX_RE: Final = re.compile(rf"[{_APOSTROPHES}][dt][ae]")
_EDGE_RE: Final = re.compile(r"^[\W_]+|[\W_]+$")
_BEFORE_WORD_RE: Final = re.compile(r"([^\W\d_]{1,32})\s+\Z")
_AFTER_WORD_RE: Final = re.compile(r"\s+([^\W\d_]{1,32})")
_CF_DROP: Final = {ord(char): None for char in CF_CHARS}
_NEIGHBOUR_CHARS: Final = 40
_MIN_PART: Final = 2
_MAX_PART: Final = 64
_BAD_CHARS: Final = frozenset("[]@")


def _capitalised(word: str) -> bool:
    return word[0].isupper() and (word[1:].islower() or word.isupper())


def _is_place(text: str, end: int) -> bool:
    """True if the name ending at `end` carries a locative or ablative suffix (`Ankara'dan`)."""
    return _PLACE_SUFFIX_RE.match(text, end) is not None


def _groups(pattern: re.Pattern[str], text: str, folded: str) -> list[tuple[int, int, str]]:
    """`(start, end, name)` of every capitalised name group the pattern finds."""
    found: list[tuple[int, int, str]] = []
    for match in pattern.finditer(folded):
        for group in range(1, pattern.groups + 1):
            start, end = match.span(group)
            if start == -1 or not _capitalised(text[start:end]):
                break  # a second name only counts if the first one did
            if (
                tr_casefold(text[start:end]) in NOT_NAMES
                or ascii_fold(text[start:end]) in _NOT_NAMES_FOLDED
            ):
                continue
            found.append((start, end, text[start:end]))
    return found


def find_patterns(text: str) -> Patterns:
    """The names `text` introduces with a pattern, strong ones apart from the weak `ben X`.

    The patterns run on the detection copy of the text (zero-width characters dropped: `Ah\u200bmet
    Bey` is `Ahmet Bey`); the offsets of a weak hit are mapped back to `text`.
    """
    norm = normalize_numbers(text, words=False)
    clean = norm.text
    folded = tr_casefold(clean)
    strong = sorted(hit for pattern in _STRONG for hit in _groups(pattern, clean, folded))
    weak = [
        WeakHit(name, *norm.to_raw(start, end))
        for start, end, name in _groups(_WEAK, clean, folded)
        if not _is_place(clean, end)
    ]
    seen: set[str] = set()
    names: list[str] = []
    for _, _, name in strong:
        key = ascii_fold(name)
        if key not in seen:
            seen.add(key)
            names.append(name)
    return Patterns(tuple(names), tuple(sorted(weak, key=lambda hit: hit.start)))


def pattern_names(text: str) -> tuple[str, ...]:
    """Names introduced by `adım`, `sayın`/`bay`/`bayan` or followed by `Bey`/`Hanım`."""
    return find_patterns(text).strong


def _usable_part(part: str) -> bool:
    return (
        _MIN_PART <= len(part) <= _MAX_PART
        and any(char.isalpha() for char in part)
        and not any(char.isdigit() or char in _BAD_CHARS for char in part)
        and tr_casefold(part) not in HONORIFICS
    )


def _forms(part: str) -> list[str]:
    """What one whitespace-separated piece of LLM output stands for: the name, its hyphen parts."""
    if any(char in _BAD_CHARS for char in part):
        return []
    whole = _EDGE_RE.sub("", _APOSTROPHE_RE.split(part, maxsplit=1)[0])
    pieces = [_EDGE_RE.sub("", piece) for piece in whole.split("-")]
    forms = [whole, *pieces] if len(pieces) > 1 else [whole]
    return [form for form in forms if _usable_part(form)]


def usable_names(candidates: Iterable[str]) -> tuple[str, ...]:
    """LLM output reduced to name parts: no titles, placeholders, digits, junk; deduplicated.

    A suffix after an apostrophe is cut off, punctuation at both ends is stripped and a hyphenated
    name gives the parts and the compound.
    """
    seen: set[str] = set()
    names: list[str] = []
    for candidate in candidates:
        for part in candidate.split():
            for name in _forms(part):
                key = ascii_fold(name)
                if key not in seen:
                    seen.add(key)
                    names.append(name)
    return tuple(names)


def _in_word(char: str, *, digits: bool) -> bool:
    """Letters (and digits before a name) belong to a word; U+02BC is a letter but an apostrophe."""
    if char in _APOSTROPHES:
        return False
    return char.isalnum() if digits else char.isalpha()


def _occurrences(text: str, folded: str, key: str) -> Iterable[tuple[int, int]]:
    start = folded.find(key)
    while start != -1:
        end = start + len(key)
        starts_word = start == 0 or not _in_word(text[start - 1], digits=True)
        ends_word = end == len(text) or not _in_word(text[end], digits=False)
        if starts_word and ends_word:
            yield start, end
        start = folded.find(key, start + 1)


class _Beside:
    """Whether a calendar-word occurrence (raw) stands right next to a title or a masked name.

    Called on the occurrences in text order; each one it accepts counts as a masked name for the
    ones after it (`Pazar Pazar`). Masked names are kept as sets of their ends and starts, and
    only the whitespace run on each side of the word is read, so many occurrences cost linear
    time, not occurrences times names.
    """

    def __init__(self, text: str, spans: Iterable[Span]) -> None:
        names = [span for span in spans if span.type is PiiType.NAME]
        self._text = text
        self._ends = {span.end for span in names}
        self._starts = {span.start for span in names}

    def __call__(self, start: int, end: int) -> bool:
        if not self._beside(start, end):
            return False
        self._ends.add(end)
        self._starts.add(start)
        return True

    def _beside(self, start: int, end: int) -> bool:
        text = self._text
        before = _BEFORE_WORD_RE.search(text[max(0, start - _NEIGHBOUR_CHARS) : start])
        after = _AFTER_WORD_RE.match(text[end : end + _NEIGHBOUR_CHARS])
        for neighbour in (before, after):
            if neighbour is not None and tr_casefold(neighbour.group(1)) in HONORIFICS:
                return True
        gap_start, gap_end = start, end
        while gap_start > 0 and text[gap_start - 1].isspace():
            gap_start -= 1
        while gap_end < len(text) and text[gap_end].isspace():
            gap_end += 1
        return any(index in self._ends for index in range(gap_start, start)) or any(
            index in self._starts for index in range(end + 1, gap_end + 1)
        )


def _free(
    found: Iterable[tuple[int, int]],
    blockers: Iterable[Span],
    accept: Callable[[int, int], bool] | None = None,
) -> list[tuple[int, int]]:
    """The occurrences (in text order) that overlap no blocker and no occurrence kept before
    them, and that `accept` (if given) takes.

    One walk over both sorted lists: `reach` is the furthest end of anything that starts before
    the current occurrence ends, so many occurrences cost `n log n`, not `n * m`.
    """
    ordered = sorted((span.start, span.end) for span in blockers)
    kept: list[tuple[int, int]] = []
    index = 0
    reach = -1
    for start, end in found:
        while index < len(ordered) and ordered[index][0] < end:
            reach = max(reach, ordered[index][1])
            index += 1
        if reach <= start and (accept is None or accept(start, end)):
            kept.append((start, end))
            reach = end
    return kept


def _raw_occurrences(norm: Normalized, folded: str, key: str) -> list[tuple[int, int]]:
    return [norm.to_raw(start, end) for start, end in _occurrences(norm.text, folded, key)]


def name_spans(
    text: str, names: Iterable[str], detector: Detector, *, exclude: Sequence[Span]
) -> tuple[Span, ...]:
    """Every occurrence of every name, longest first; none overlaps another or `exclude`.

    Names are looked up on the detection copy and mapped back to raw offsets. A calendar word
    comes last and only counts next to a title or a name part (`_Beside`).
    """
    norm = normalize_numbers(text, words=False)
    folded = ascii_fold(norm.text)
    keys = {ascii_fold(name).translate(_CF_DROP) for name in names if name}
    ordered = sorted(keys, key=len, reverse=True)
    calendar = [key for key in ordered if key in _CALENDAR_FOLDED]
    taken: list[Span] = []
    for key in [key for key in ordered if key not in _CALENDAR_FOLDED] + calendar:
        blockers = [*exclude, *taken]
        accept = _Beside(text, blockers) if key in _CALENDAR_FOLDED else None
        found = _free(_raw_occurrences(norm, folded, key), blockers, accept)
        taken.extend(Span(start, end, PiiType.NAME, detector) for start, end in found)
    return tuple(sorted(taken))
