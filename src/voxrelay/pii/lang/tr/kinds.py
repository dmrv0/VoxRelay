"""Keyword-anchored PII that is not a number or an e-mail address: plates, birth dates, places.

Rules (pure; every span is in raw offsets, none carries a value). Booking dates and times are
never part of any of them: swallowing one is a defect, not "failing safe".

- `PLATE`: a Turkish licence plate shape `34 ABC 123`. Without a keyword only upper-case letters
  count, one letter or three, and never a currency code (`25 TL 100`, `30 USD 250`); with `plaka`
  within three tokens before it any case and any of one to three letters count.
- `DOB`: the date after `doğum tarihi` (any date: `15.03.1985`, `15 03 1985`, `15 Mart 85`,
  `3 Mayıs`, spoken), after `doğdum`, or right before `doğdum` (`15 Mart 1985'te doğdum`). After
  `doğum günü` a date counts only if it has a year before the year of the call (`reference_year`,
  passed in, never the clock; a two-digit year is read as 19xx or 20xx, whichever is not after it):
  `doğum günüm 15.03.1985` is a birth date, `doğum günü 7 Kasım` and `doğum günü ... 05.03.2027
  tarihinde randevu` (the call's year or later) are bookings. With no reference year every
  explicit year after `doğum günü` counts and a date without one does not. On this cue the year
  must be four digits or the date `dd.mm.yy`, and a two-digit year after a month name counts only
  above 23 (`15 Mart 85`; `7 Kasım 14'te` and `3 Kasım 10 da` are an hour, not a year); a year
  with a time suffix never counts. After `doğum tarih...` and `doğdum` the cue is explicit and any
  year goes.
- `ADDRESS`: starts only at a street word in name form (`Mahallesi`, `Sokağı`, `Sokak`, `Caddesi`,
  `Bulvarı`, `Apartmanı`, each with any case suffix: `Mahallesinde`, `Caddesi'nde`) with a token
  directly before it (a name, in any case) or `No` or a number after it; the bare `Sokak` needs a
  capitalised name before it (`Her sokak aynı` is no address); or at the abbreviations `mah.`
  `sok.` `cad.` `apt.` between capitalised neighbours. It runs to the sentence end or twelve
  tokens, plus up to two capitalised tokens (or one of any case) right before the street word, and
  stops before any date, time, weekday, month, `yarın`, `bugün`, `saat`, `randevu...`,
  `rezervasyon...`, day number (`5 Kasım`) or protected booking span
  (`voxrelay.pii.lang.tr.temporal`), unless a street word follows within two tokens (`19 Mayıs
  Caddesi`, `Saat Kulesi yanı`). `no`, `kat` and `daire` only extend a phrase that is already
  started (after the twelve-token cap); they never start one.

Spans never overlap `taken` (what the number and e-mail detectors own); an address is cut around
such spans and each part is masked. A plate that touches a protected booking span is dropped,
with `plaka` or without (`plakanız, 8.00 ve 10.00`: `00 ve 10` has a plate's shape).
"""

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from voxrelay.pii.lang.tr.numbers import is_number_word, normalize_numbers
from voxrelay.pii.lang.tr.temporal import BOOKING_PREFIXES, BOOKING_WORDS, protected_in
from voxrelay.pii.model import Detector, PiiType, Ranged, Span, cut_around, overlaps
from voxrelay.pii.text import ascii_fold, tr_casefold

_PLATE_RE: Final = re.compile(r"(?<!\w)\d{2}\s?([^\W\d_]{1,3})\s?\d{2,4}(?!\w)")
_PLATE_KEYWORD_RE: Final = re.compile(r"(?<![^\W\d_])plaka")
_PLATE_KEYWORD_TOKENS: Final = 3
_CURRENCY_CODES: Final = frozenset({"TL", "YTL", "USD", "EUR", "GBP", "TRY"})
_BARE_PLATE_LETTERS: Final = frozenset({1, 3})  # two letters need the keyword
_MONTHS = "ocak|şubat|mart|nisan|mayıs|haziran|temmuz|ağustos|eylül|ekim|kasım|aralık"
_MONTH_NAMES: Final = frozenset(_MONTHS.split("|"))
_YEAR = r"\d{2,4}(?!\d|[:.]\d)"
_DATE = (
    r"\d{1,2}\s*[./-]\s*\d{1,2}\s*[./-]\s*\d{2,4}(?!\d)"
    r"|\d{1,2}\s+\d{1,2}\s+\d{4}(?!\d)"
    rf"|\d{{1,2}}\s+(?:{_MONTHS})\w*(?:\s+{_YEAR}|,\s*\d{{4}}(?!\d|[:.]\d))?"
    rf"|(?:{_MONTHS})\w*\s+\d{{4}}(?!\d)"
)
_LEAD = r"(?<![^\W\d_])"
# Up to two words between a cue and its date: no placeholder, nothing that ends a clause, and not a
# booking word (`doğum tarihim 15.03.1990, randevu 5 Kasım`: one date per cue).
_GAP = r"(?:\s+(?!randevu|rezervasyon)[^\s\d\[\]]*[^\s\d\[\].,;:!?…]){0,2}?"
_BIRTH_RE: Final = re.compile(
    rf"{_LEAD}(?:doğum\s+tarih\w*|doğdum|doğumlu\w*){_GAP}\s+(?P<date>{_DATE})"
)
_BIRTHDAY_RE: Final = re.compile(rf"{_LEAD}doğum\s+gün\w*{_GAP}\s+(?P<date>{_DATE})")
_BORN_AFTER_RE: Final = re.compile(
    rf"(?<![\w.])(?P<date>{_DATE})(?:['\u2019]\w+)?{_GAP}\s+(?:doğdum|doğumlu\w*)(?![^\W\d_])"
)
_TRAILING_YEAR_RE: Final = re.compile(r"(\d{2,4})\s*\Z")
_NUMERIC_DATE_RE: Final = re.compile(r"\d{1,2}\s*([./-])\s*\d{1,2}\s*\1\s*\d{2}")
_LAST_HOUR: Final = 23
_TOKEN_RE: Final = re.compile(r"\S+")
_APOSTROPHE_RE: Final = re.compile(r"['\u2019]")
# A street word with any case suffix (`Mahallesinde`, `Sokağında`); the bare `sokak` is its own form
# because a word that merely starts with it (`sokaktaki`) is not a street name.
_NAME_FORM_RE: Final = re.compile(r"(?:mahallesi|sokagi|caddesi|bulvari|apartmani)\w*")
_BARE_FORM: Final = "sokak"
# Capitalised only because they start a sentence: never the name before a bare `Sokak`.
_NOT_STREET_NAMES: Final = frozenset(
    "her bu şu o bir tüm bütün hangi bazı diğer aynı ve ama çünkü şimdi bizim sizin benim".split()
)
_STREET_LOOKAHEAD: Final = 2
# A house number with a case suffix (`12'de`, `5'te`): bare, it would look like an hour.
_HOUSE_NUMBER_RE: Final = re.compile(r"\d{1,4}['\u2019]\w+")
# `mah.` `sok.` `cad.` `apt.` also end a sentence (`... bunu sok.`), so they only count between
# capitalised neighbours: `Gül Mah. Papatya`.
_ABBREVIATION_RE: Final = re.compile(r"[\W_]*(?:mah|sok|cad|apt)\.")
_EXTENDERS: Final = frozenset({"no", "kat", "daire"})
_NUMBER_WORDS: Final = frozenset({"no", "numara", "num"})
_ABBREVIATIONS: Final = frozenset({"mah", "sok", "cad", "apt", "no", "kat", "blv", "bul", "sk"})
_STOP_WORDS: Final = BOOKING_WORDS
_BOOKING_PREFIXES: Final = BOOKING_PREFIXES
_TIME_OR_DATE_RE: Final = re.compile(r"\d{1,2}[:.]\d{2}(?::\d{2})?|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}")
_SPACED_DATE_RE: Final = re.compile(r"(?:0?[1-9]|[12]\d|3[01]) (?:0?[1-9]|1[0-2]) (?:19|20)\d{2}")
_SENTENCE_END: Final = ".!?…"
_TRAILING: Final = ".,;:!?…"
_ADDRESS_TOKENS: Final = 12
_ADDRESS_PREFIX_TOKENS: Final = 2
_SHORT_YEAR_DIGITS: Final = 2


def _plate_spans(
    text: str, folded: str, taken: Sequence[Span], protected: Sequence[Ranged]
) -> list[Span]:
    starts = [match.start() for match in _TOKEN_RE.finditer(text)]
    keywords = [match.start() for match in _PLATE_KEYWORD_RE.finditer(folded)]
    spans: list[Span] = []
    for match in _PLATE_RE.finditer(text):
        if overlaps(match.start(), match.end(), [*taken, *protected]):
            continue
        near = _keyword_before(keywords, starts, match.start())
        if near or _bare_plate(match.group(1)):
            detector = Detector.CONTEXT if near else Detector.REGEX
            spans.append(Span(match.start(), match.end(), PiiType.PLATE, detector))
    return spans


def _bare_plate(letters: str) -> bool:
    """Letters that make a plate without the keyword: upper case, 1 or 3, not a currency code."""
    return (
        letters.isupper() and len(letters) in _BARE_PLATE_LETTERS and letters not in _CURRENCY_CODES
    )


def _keyword_before(keywords: list[int], starts: list[int], position: int) -> bool:
    index = bisect_right(keywords, position - 1) - 1
    if index < 0:
        return False
    here = bisect_right(starts, position) - 1
    return here - (bisect_right(starts, keywords[index]) - 1) <= _PLATE_KEYWORD_TOKENS


def _birth_year(digits: str, reference_year: int | None) -> bool:
    """True if the year `digits` is before `reference_year` (any year when it is None)."""
    if reference_year is None:
        return True
    year = int(digits)
    if len(digits) == _SHORT_YEAR_DIGITS:
        year += 2000 if 2000 + year <= reference_year else 1900
    return year < reference_year


def _birthday_date(match: re.Match[str], folded: str, reference_year: int | None) -> bool:
    """A date after `doğum günü` that is a birth date and cannot be an hour (`7 Kasım 14'te`)."""
    date = match.group("date")
    year = _TRAILING_YEAR_RE.search(date)
    if year is None or not _birth_year(year.group(1), reference_year):
        return False
    if len(year.group(1)) > _SHORT_YEAR_DIGITS:
        return True
    numeric = _NUMERIC_DATE_RE.fullmatch(date) is not None
    suffixed = _APOSTROPHE_RE.match(folded, match.end("date")) is not None
    return (numeric or int(year.group(1)) > _LAST_HOUR) and not suffixed


def _dob_ranges(folded: str, reference_year: int | None) -> list[tuple[int, int]]:
    found = [
        match.span("date")
        for pattern in (_BIRTH_RE, _BORN_AFTER_RE)
        for match in pattern.finditer(folded)
    ]
    found += [
        match.span("date")
        for match in _BIRTHDAY_RE.finditer(folded)
        if _birthday_date(match, folded, reference_year)
    ]
    return found


def _dob_spans(text: str, taken: Sequence[Span], reference_year: int | None) -> list[Span]:
    norm = normalize_numbers(text)
    spans: list[Span] = []
    for first, last in sorted(set(_dob_ranges(tr_casefold(norm.text), reference_year))):
        start, end = norm.to_raw(first, last)
        if not overlaps(start, end, [*taken, *spans]):
            spans.append(Span(start, end, PiiType.DOB, Detector.CONTEXT))
    return spans


@dataclass(frozen=True)
class _Token:
    start: int
    end: int
    text: str
    booked: bool = False  # inside a protected booking span

    @property
    def word(self) -> str:
        return tr_casefold(self.text).strip(_TRAILING + "()\"'")

    @property
    def base(self) -> str:
        """The word without an apostrophe suffix (`Kasım'da` is `kasım`)."""
        return _APOSTROPHE_RE.split(self.word, maxsplit=1)[0]

    def ends_sentence(self) -> bool:
        if self.text[-1] not in _SENTENCE_END:
            return False
        return self.word not in _ABBREVIATIONS or self.text[-1] != "."

    def capitalised(self) -> bool:
        return self.text[0].isupper() and not self.ends_sentence()

    def named(self) -> bool:
        """A word that can be the name before a street word, in any case."""
        return self.text[0].isalpha() and not self.ends_sentence()

    def ordinal(self) -> bool:
        """`5.` as in `5. Sokak`: a number that names the street."""
        return self.text[-1] == "." and self.text[:-1].isdigit()


def _name_form(token: _Token) -> str | None:
    """`inflected` for a street word with a case suffix, `bare` for `sokak`, else None."""
    word = ascii_fold(token.base)
    if _NAME_FORM_RE.fullmatch(word) is not None:
        return "inflected"
    return "bare" if word == _BARE_FORM else None


def _street_word_near(tokens: list[_Token], index: int) -> bool:
    """A street word in one of the next two tokens: the date-like words are a street's name."""
    following = tokens[index + 1 : index + 1 + _STREET_LOOKAHEAD]
    return any(_name_form(token) is not None for token in following)


def _is_stop(tokens: list[_Token], index: int) -> bool:
    """A date, time, weekday, month, day number or booking word: never part of an address.

    Unless a street word follows within two tokens (`19 Mayıs Caddesi`).
    """
    return _is_booking(tokens, index) and not _street_word_near(tokens, index)


def _is_house_number(tokens: list[_Token], index: int) -> bool:
    """`12'de` right after `no`, `numara`, `daire`, `kat` or a street word: part of the address."""
    if index == 0 or _HOUSE_NUMBER_RE.fullmatch(tokens[index].word) is None:
        return False
    before = tokens[index - 1]
    return before.word in _EXTENDERS | _NUMBER_WORDS or _name_form(before) is not None


def _is_booking(tokens: list[_Token], index: int) -> bool:
    token = tokens[index]
    base = token.base
    if _is_house_number(tokens, index):
        return False
    if token.booked or base.startswith(_BOOKING_PREFIXES) or _TIME_OR_DATE_RE.fullmatch(base):
        return True
    if base in _STOP_WORDS:
        following = tokens[index + 1 : index + 2]
        return base != "saat" or not (following and following[0].base == "kulesi")
    return _is_number(base) and (_day_number(tokens, index) or _spaced_date(tokens, index))


def _is_number(word: str) -> bool:
    return word.isdigit() or is_number_word(word)


def _spaced_date(tokens: list[_Token], index: int) -> bool:
    """`11 3 2027`: a day, a month and a year as three number tokens."""
    return (
        index + 2 < len(tokens)
        and _SPACED_DATE_RE.fullmatch(" ".join(token.base for token in tokens[index : index + 3]))
        is not None
    )


def _day_number(tokens: list[_Token], index: int) -> bool:
    """True if the number tokens from `index` on (`5`, `on beş`) are followed by a month."""
    last = index
    while last + 1 < len(tokens) and _is_number(tokens[last + 1].base):
        last += 1
    return last + 1 < len(tokens) and tokens[last + 1].base in _MONTH_NAMES


def _followed_by_number(tokens: list[_Token], index: int) -> bool:
    if index + 1 >= len(tokens):
        return False
    following = tokens[index + 1]
    return following.word in _NUMBER_WORDS or (
        (following.word.isdigit() or _is_house_number(tokens, index + 1))
        and not _is_stop(tokens, index + 1)
    )


def _phrase_start(tokens: list[_Token], index: int, floor: int, *, any_case: bool) -> int:
    """First token of the phrase: up to two capitalised tokens before the street word.

    A name form with no capitalised token before it takes one token of any case instead.
    """
    first = index
    while (
        first - 1 >= floor
        and index - first < _ADDRESS_PREFIX_TOKENS
        and tokens[first - 1].capitalised()
    ):
        first -= 1
    if first == index and any_case and first - 1 >= floor and tokens[first - 1].named():
        first -= 1
    if tokens[first].base in _MONTH_NAMES and first > floor and tokens[first - 1].base.isdigit():
        first -= 1  # a date-like street name: `23 Nisan Sokak`
    return first


def _is_named(tokens: list[_Token], index: int, floor: int, *, bare: bool) -> bool:
    """A name before the street word (any case; a bare `Sokak` needs a capitalised one)."""
    if index > 0 and tokens[index - 1].ordinal():
        return True
    if index - 1 < floor:
        return False
    before = tokens[index - 1]
    if bare:
        return before.capitalised() and before.word not in _NOT_STREET_NAMES
    return before.named()


def _starts_address(tokens: list[_Token], index: int, floor: int) -> int | None:
    """The phrase's first token if the token at `index` is a street word that starts one."""
    token = tokens[index]
    form = _name_form(token)
    if form is not None:
        if _is_named(tokens, index, floor, bare=form == "bare") or _followed_by_number(
            tokens, index
        ):
            return _phrase_start(tokens, index, floor, any_case=True)
        return None
    if _ABBREVIATION_RE.match(tr_casefold(token.text)) is None:
        return None
    before = index > 0 and tokens[index - 1].capitalised()
    after = index + 1 < len(tokens) and tokens[index + 1].text[0].isupper()
    return _phrase_start(tokens, index, floor, any_case=False) if before or after else None


def _address_end(tokens: list[_Token], first: int) -> int:
    """Index of the last token of the phrase that starts at the street word `first`."""
    last = first
    while last + 1 < len(tokens) and last - first + 1 < _ADDRESS_TOKENS:
        if tokens[last].ends_sentence() or _is_stop(tokens, last + 1):
            return last
        last += 1
    while (
        last + 1 < len(tokens)
        and not tokens[last].ends_sentence()
        and tokens[last + 1].word in _EXTENDERS
        and not _is_stop(tokens, min(last + 2, len(tokens) - 1))
    ):
        last = min(last + 2, len(tokens) - 1)
    return last


def _address_ranges(text: str, protected: Sequence[Ranged]) -> list[tuple[int, int]]:
    tokens = [
        _Token(m.start(), m.end(), m.group(), overlaps(m.start(), m.end(), protected))
        for m in _TOKEN_RE.finditer(text)
    ]
    ranges: list[tuple[int, int]] = []
    floor = 0  # the first token an address may start at: nothing before it is free
    index = 0
    while index < len(tokens):
        first = _starts_address(tokens, index, floor)
        if first is None:
            index += 1
            continue
        last = _address_end(tokens, index)
        end = tokens[last].end
        while end > tokens[first].start + 1 and (
            text[end - 1] in _TRAILING or text[end - 1].isspace()
        ):
            end -= 1
        ranges.append((tokens[first].start, end))
        floor = index = last + 1
    return ranges


def _address_spans(text: str, blockers: Sequence[Span], protected: Sequence[Ranged]) -> list[Span]:
    spans: list[Span] = []
    for start, end in _address_ranges(text, protected):
        for begin, finish in cut_around(start, end, blockers):
            piece = text[begin:finish]
            lead = len(piece) - len(piece.lstrip())
            if piece.strip():
                spans.append(
                    Span(
                        begin + lead,
                        finish - (len(piece) - len(piece.rstrip())),
                        PiiType.ADDRESS,
                        Detector.CONTEXT,
                    )
                )
    return spans


def kind_spans(
    text: str,
    taken: Sequence[Span],
    reference_year: int | None = None,
    protected: Sequence[Ranged] | None = None,
) -> tuple[Span, ...]:
    """Plate, birth date and address spans that do not overlap `taken`, sorted.

    `protected` are the booking spans of `voxrelay.pii.lang.tr.temporal` (computed here if None).
    """
    folded = tr_casefold(text)
    guard = protected_in(text) if protected is None else protected
    plates = _plate_spans(text, folded, taken, guard)
    dates = _dob_spans(text, [*taken, *plates], reference_year)
    addresses = _address_spans(text, [*taken, *plates, *dates], guard)
    return tuple(sorted([*plates, *dates, *addresses]))
