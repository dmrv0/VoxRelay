"""English street addresses as spans (pure; found on the number-normalized copy, raw offsets out).

An address ends at a street word (`Street`, `St`, `Road`, `Rd`, `Avenue`, ... `Highway`, `Hwy`)
with one to four name words right before it (`Larchmont Road`, `5th Avenue`, `St Mary's Road`),
optionally led by a house number (`42`, `42a`, `12-14`, spoken `forty two`):

- the name words and the street word are capitalised; within eight tokens after an address
  keyword (`address`, `live at`, `I live`, `located at`, `deliver to`, ...) any case counts
  (`my address is 42 larchmont road`), and so does one to three words between a house number and
  a written-out street word right after `at`, `on`, `it's`, `is`, `to`, `from` or `number`
  (`it's 7 privet drive`; `at 7 pm` and `on 7 May` have no street word);
- `St` and `Dr` are a street word only after a house number or near a keyword: `Dr Okafor` and
  `Ask Dr Okafor` are a title, `42 Elm Dr` is a drive;
- extenders: `Flat|Apartment|Apt|Suite|Unit|Floor N` before the phrase or right after the street
  word (`Flat 3, 7 Rowan Close`), up to three capitalised city words right after (`, Oldham`),
  and a postcode right after that (`OL1 1AA`, spoken too) join it.

Name and city words are never a sentence start filler (`The Way we work`, `Road works`), never a
booking word (`March`, `Tuesday`, `tomorrow`) and never inside a protected booking span
(`voxrelay.pii.lang.en.temporal`): an address stops before `Main Street at four pm` and never
starts at a date. Two exceptions take a booking span over, like the Turkish `19 Mayıs Caddesi`:
a booked hour right before one name word and a street word (`I live at 22 baker street`) and a
house number, a calendar word, then the street word (`42 March Street`). The phrase is also cut
around the other protected spans, `taken` and the other kinds.
Every regex is anchored at a token and the ranges are indexed (`kinds_index`), so a long text costs
linear time; nothing is cached.
"""

import re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

from voxrelay.pii.lang.en.kinds_codes import piece_spans, postcode_end
from voxrelay.pii.lang.en.kinds_index import Blockers
from voxrelay.pii.lang.en.temporal import is_booking_word, is_calendar_word
from voxrelay.pii.model import Detector, PiiType, Ranged, Region, Span, overlaps
from voxrelay.pii.normalize import Normalized
from voxrelay.pii.text import en_casefold

_STREET_WORDS: Final = frozenset(
    "street st road rd avenue ave lane ln drive dr boulevard blvd court ct close crescent way "
    "place pl terrace square sq grove gardens mews row hill parkway highway hwy".split()
)
_ABBREVIATIONS: Final = frozenset(
    "st rd ave ln dr blvd ct pl sq hwy apt".split()
)  # their `.` does not end a sentence
_AMBIGUOUS: Final = frozenset({"st", "dr"})  # Saint and Doctor before a name
_EXTENDERS: Final = frozenset({"flat", "apartment", "apt", "suite", "unit", "floor"})
# Capitalised because they start a sentence or are function words: never a street or city name.
_NOT_NAMES: Final = frozenset(
    "i i'm i'll i've the a an my your our their his her its it's it we you they he she this that "
    "these those and or but so then on in at by to of from for with near off opposite behind past "
    "along down up just every each no yes ok okay well hi hello thanks thank please sorry sure "
    "right great is was are be live lives living address located deliver delivery number "
    "mr mrs ms miss dr".split()
)
_ADDRESS_KEYWORD_RE: Final = re.compile(
    r"(?<![^\W\d_])(?:address(?:es)?|li(?:ve|ves|ving)\s+(?:at|on|in)|i\s+live|located\s+at"
    r"|deliver(?:ed|y)?\s+to|ship(?:ped)?\s+to|send\s+(?:it\s+)?to|moved\s+to)(?![^\W\d_])"
)
# Right before a house number they make a lower-case `7 privet drive` an address.
_LEADS: Final = frozenset("at on it's its is to from number".split())
_TOKEN_RE: Final = re.compile(r"\S+")
_HOUSE_RE: Final = re.compile(r"\d{1,5}[a-z]?(?:-\d{1,5}[a-z]?)?")
_UNIT_RE: Final = re.compile(r"\d{1,4}[a-z]?|[a-z]\d{0,3}")
_ORDINAL_RE: Final = re.compile(r"\d{1,3}(?:st|nd|rd|th)")
_CITY_RE: Final = re.compile(r"[^\W\d_]{2,}(?:[\-'][^\W\d_]+)*")
_EDGE: Final = ".,;:!?…()\"'"
_SENTENCE_END: Final = ".!?…"
_MAX_NAMES: Final = 4
_MAX_LED: Final = 3
_MAX_STREET_WORDS: Final = 2
_MAX_EXTENDERS: Final = 2
_MAX_CITY: Final = 3
_KEYWORD_TOKENS: Final = 8


@dataclass(frozen=True)
class _Token:
    start: int
    end: int
    text: str = field(repr=False)
    booked: bool = False  # inside a protected booking span

    @property
    def word(self) -> str:
        return en_casefold(self.text).strip(_EDGE)

    def ends_sentence(self) -> bool:
        """`.`, `!`, `?` at the end, except the `.` of an abbreviation (`St.`, `Apt.`)."""
        if self.text[-1] not in _SENTENCE_END:
            return False
        return self.text[-1] != "." or self.word not in _ABBREVIATIONS

    def capitalised(self) -> bool:
        return self.text.lstrip(_EDGE)[:1].isupper()


def _name_word(token: _Token, *, any_case: bool) -> bool:
    """A word that can name a street: capitalised (any case near a keyword), or `5th`."""
    word = token.word
    if token.booked or token.ends_sentence() or not word:
        return False
    if _ORDINAL_RE.fullmatch(word):
        return True
    if not word[0].isalpha() or word in _NOT_NAMES or word in _EXTENDERS:
        return False
    return (any_case or token.capitalised()) and not is_booking_word(word)


def _house_number(token: _Token) -> bool:
    return (
        not token.booked
        and not token.ends_sentence()
        and _HOUSE_RE.fullmatch(token.word) is not None
    )


def _extender(tokens: Sequence[_Token], index: int) -> bool:
    """`Flat 3` starting at `index` (the token after it exists): an extender word, then a unit."""
    word, unit = tokens[index], tokens[index + 1]
    return (
        word.word in _EXTENDERS
        and not word.booked
        and not word.ends_sentence()
        and not unit.booked
        and _UNIT_RE.fullmatch(unit.word) is not None
    )


def _street_word(token: _Token, *, keyed: bool) -> bool:
    return not token.booked and token.word in _STREET_WORDS and (keyed or token.capitalised())


def _bare_house(token: _Token) -> bool:
    """A house number with nothing glued after it (`22`, not `22,`), booked or not."""
    return token.text[-1].isalnum() and _HOUSE_RE.fullmatch(token.word) is not None


def _forced(tokens: Sequence[_Token], first: int, index: int, floor: int) -> int | None:
    """The house number's index if a booking span holds the start of a street address.

    `at 22 baker street` (the hour is a house number when a street word follows within two
    tokens) and `42 March Street` (a calendar word right before the street word, after a house
    number), like the Turkish `19 Mayıs Caddesi`. None if neither applies.
    """
    if index - first == 1 and first > floor and tokens[first - 1].booked:
        return first - 1 if _bare_house(tokens[first - 1]) else None
    calendar = tokens[index - 1]
    if first == index and index - 2 >= floor and calendar.text[-1].isalnum():
        if is_calendar_word(calendar.word) and _bare_house(tokens[index - 2]):
            return index - 2
    return None


def _start(
    tokens: Sequence[_Token], index: int, floor: int, *, keyed: bool
) -> tuple[int, int | None] | None:
    """The phrase's first token if the token at `index` is a street word that ends a name, and
    the index of a booked house number the phrase takes over (`_forced`), if any."""
    token = tokens[index]
    if not _street_word(token, keyed=keyed):
        return None
    first = index
    while (
        first > floor
        and index - first < _MAX_NAMES
        and _name_word(tokens[first - 1], any_case=keyed)
    ):
        first -= 1
    forced = _forced(tokens, first, index, floor)
    if forced is not None:
        first = forced + 1
    elif first == index:
        return None
    numbered = forced is not None or (first > floor and _house_number(tokens[first - 1]))
    if numbered:
        first -= 1
    if token.word in _AMBIGUOUS and not (numbered or keyed):
        return None
    for _ in range(_MAX_EXTENDERS):
        if first - 2 < floor or not _extender(tokens, first - 2):
            break
        first -= 2
    return first, forced


def _postcode_after(text: str, position: int) -> int | None:
    """The end of a postcode right after `position` (past spaces and commas), or None."""
    while position < len(text) and (text[position].isspace() or text[position] == ","):
        position += 1
    return postcode_end(text, position)


def _city_word(text: str, token: _Token) -> bool:
    return (
        _CITY_RE.fullmatch(token.word) is not None
        and _name_word(token, any_case=False)
        and _postcode_after(text, token.start) is None
    )


def _end(text: str, tokens: Sequence[_Token], index: int, *, keyed: bool) -> int:
    """The end offset of the phrase whose (first) street word is at `index`."""
    last = index

    def free(step: int) -> bool:  # `step` tokens on is inside the text and the sentence
        return last + step < len(tokens) and not tokens[last].ends_sentence()

    while last - index + 1 < _MAX_STREET_WORDS and free(1):
        if not _street_word(tokens[last + 1], keyed=keyed):
            break
        last += 1
    for _ in range(_MAX_EXTENDERS):
        if not (free(2) and _extender(tokens, last + 1)):
            break
        last += 2
    for _ in range(_MAX_CITY):
        if not (free(1) and _city_word(text, tokens[last + 1])):
            break
        last += 1
    postcode = None if tokens[last].ends_sentence() else _postcode_after(text, tokens[last].end)
    return tokens[last].end if postcode is None else postcode


def _keyed(keywords: Sequence[int], index: int) -> bool:
    """True if an address keyword starts at most eight tokens before the token at `index`."""
    position = bisect_left(keywords, index) - 1
    return position >= 0 and index - keywords[position] <= _KEYWORD_TOKENS


def _led(tokens: Sequence[_Token], index: int, floor: int) -> bool:
    """True if the street word at `index` (written out, not `rd`) ends a lower-case address led
    by a house number right after a lead word: `it's 7 privet drive`, `on 12 acacia avenue`."""
    if tokens[index].word in _ABBREVIATIONS:
        return False
    first = index
    while (
        first > floor and index - first < _MAX_LED and _name_word(tokens[first - 1], any_case=True)
    ):
        first -= 1
    house = first - 1
    return (
        first < index
        and house - 1 >= floor
        and _bare_house(tokens[house])
        and tokens[house - 1].word in _LEADS
        and not tokens[house - 1].ends_sentence()
    )


def _ranges(text: str, tokens: Sequence[_Token]) -> list[tuple[int, int, int | None]]:
    """`(start, end, forced end)` offsets of each phrase; the forced end is where the booking span
    the phrase takes over ends (`_forced`), or None."""
    starts = [token.start for token in tokens]
    folded = en_casefold(text)
    keywords = [
        bisect_left(starts, match.start()) for match in _ADDRESS_KEYWORD_RE.finditer(folded)
    ]
    ranges: list[tuple[int, int, int | None]] = []
    floor = index = 0
    while index < len(tokens):
        keyed = _keyed(keywords, index) or _led(tokens, index, floor)
        found = _start(tokens, index, floor, keyed=keyed)
        if found is None:
            index += 1
            continue
        first, forced = found
        end = _end(text, tokens, index, keyed=keyed)
        taken_over = None if forced is None else tokens[index - 1].end
        ranges.append((tokens[first].start, end, taken_over))
        floor = index = bisect_left(starts, end)
    return ranges


def _tokens(norm: Normalized, guard: Blockers) -> list[_Token]:
    """The tokens of the number-normalized copy, each marked if a protected span holds it."""
    tokens = []
    for match in _TOKEN_RE.finditer(norm.text):
        booked = guard.overlaps(*norm.to_raw(match.start(), match.end()))
        tokens.append(_Token(match.start(), match.end(), match.group(), booked))
    return tokens


def address_spans(
    norm: Normalized, blockers: Sequence[Span], protected: Sequence[Ranged]
) -> list[Span]:
    """Address spans in raw offsets, cut around `blockers` and `protected`."""
    blocked, guard = Blockers(blockers), Blockers(protected)
    spans: list[Span] = []
    for first, last, forced in _ranges(norm.text, _tokens(norm, guard)):
        start, end = norm.to_raw(first, last)
        near = guard.within(start, end)
        if forced is not None:
            over = Region(start, norm.to_raw(first, forced)[1])
            near = [region for region in near if not overlaps(region.start, region.end, [over])]
        spans += piece_spans(
            norm.raw,
            (start, end),
            [*blocked.within(start, end), *near],
            PiiType.ADDRESS,
            Detector.CONTEXT,
        )
    return spans
