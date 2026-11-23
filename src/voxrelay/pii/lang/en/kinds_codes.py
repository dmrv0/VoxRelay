"""UK National Insurance numbers, UK postcodes and US ZIP codes, written or spoken (pure).

Two passes, both mapped back to raw offsets. Written shapes are matched on the copy without number
words (`normalize_numbers(..., words=False)`: there a written `OH` prefix stays letters); spoken
shapes on the number-normalized copy (`one two` is `1 2`, see `voxrelay.pii.lang.en.numbers`),
where a spoken `O` next to a number word has become `0` and a standalone `oh` or `o` is a zero
symbol too: a zero where a letter goes counts as `O` (`S O one four` is `SO14`, `A oh A one A A`
is `A0A 1AA`). Letters may be dictated one by one, `double Q` is `QQ`.

- `NINO`: two prefix letters, six digits, a suffix A to D (`QQ 12 34 56 C`, `QQ123456C`, dashed,
  with commas, spoken `Q Q one two three four five six C`), any case, valid per `nino_valid`. A
  spoken letter may be a NATO word (`Alpha Bravo ... Charlie`) or spelled out (`C for Charlie`).
  Within six tokens after `national insurance`, `NI number`, `N I number` or `NINO` the near shape
  (no suffix, or a prefix HMRC never issues) is masked too, and so is any run of six or more
  digits with up to two letters before and a suffix after (`12 34 56 78`, `QQ 1234567`, fillers
  `um` and commas between): over-mask rather than leak.
- `POSTCODE`: a UK postcode shape (`SW1A 1AA`, `M1 1AE`, `B33 8TH`). Within six tokens after
  `postcode`, `post code` or `postal code` any case and the spoken form count (letters as NATO
  words or letter names too: `bee three three, eight tee aitch`); without it only the written
  upper-case shape does. A US ZIP (five digits, or five plus four) within six tokens after `zip` or
  `zip code` is a postcode too, spoken digit by digit or written, and so is one right after a US
  state: its upper-case code (`IL 62704`, the 50 and `DC`) or its name (`California 90210`).

A code that overlaps a protected booking span reaching outside it is dropped (the shape is an
accident: `QQ 12 34 56 C` never runs into `at four`); a protected span wholly inside a code is the
accident instead (`1AM` of `SW1A 1AM` reads as a clock time) and the code is kept. Every regex is
bounded per start position, so a long text costs linear time; nothing is cached.
"""

import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Final

from voxrelay.pii.lang.en.kinds_index import Blockers
from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.validators import nino_valid, postcode_valid
from voxrelay.pii.model import Detector, PiiType, Ranged, Span, cut_around
from voxrelay.pii.normalize import Normalized
from voxrelay.pii.text import en_casefold

_LEAD = r"(?<![^\W_])"  # no letter or digit before
_TAIL = r"(?![^\W_])"  # no letter or digit after
_WORD_LEAD = r"(?<![^\W\d_])"  # no letter before
_SEP = r"(?:\s{0,2}[,.\-]?\s{0,2})"
_ZERO = r"(?i:oh?)(?![^\W_])"  # spoken pass: a standalone `oh` or `o`, a zero or the letter O
_NATO = (
    "alpha|alfa|bravo|charlie|delta|echo|foxtrot|golf|hotel|india|juliett?|kilo|lima|mike"
    "|november|oscar|papa|quebec|romeo|sierra|tango|uniform|victor|whiske?y|x-?ray|yankee|zulu"
)
# Letter names (`bee`, `aitch`, `zed`); never the common words `be`, `see`, `are`, `you`, `why`.
_LETTER_NAMES: Final = {
    "bee": "B", "cee": "C", "dee": "D", "eff": "F", "ef": "F", "gee": "G", "aitch": "H",
    "haitch": "H", "jay": "J", "kay": "K", "el": "L", "em": "M", "en": "N", "pee": "P",
    "cue": "Q", "queue": "Q", "ar": "R", "ess": "S", "tee": "T", "vee": "V", "ex": "X",
    "zed": "Z", "zee": "Z",
}  # fmt: skip
# Lower case or capitalised only: an upper-case `EL` is the two letters E and L.
_LETTER_NAME = rf"(?:{'|'.join(f'{name}|{name.capitalize()}' for name in _LETTER_NAMES)})(?![^\W_])"
_FOR_WORD = r"\s{1,2}(?i:for|as\s{1,2}in)\s{1,2}[A-Za-z]{2,12}(?![^\W_])"  # `C for Charlie`
_FOR = rf"(?:{_FOR_WORD})?"
_SUFFIX = rf"(?:[A-Da-d]{_FOR}|(?i:alfa|alpha|bravo|charlie|delta))(?![^\W_])"
_DIGIT_SEP = r"(?:[ \-]{0,2}|\s{0,2},\s{0,2})"
_LOOSE_SEP = rf"(?:{_DIGIT_SEP}(?:(?i:um|uh|erm|er)(?![^\W_]),?\s{{1,2}})?)"


def _code_patterns(*, spoken: bool) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """The NI number and postcode patterns of one pass (see the module docstring)."""
    letter = (
        rf"(?:{_ZERO}|(?i:{_NATO})(?![^\W_])|{_LETTER_NAME}|[A-Za-z0]{_FOR})"
        if spoken
        else "[A-Za-z]"
    )
    digit = rf"(?:\d|{_ZERO})" if spoken else r"\d"
    symbol = rf"(?:[A-Za-z0-9]|{_ZERO})" if spoken else "[A-Za-z0-9]"
    pair = rf"(?:(?i:double)\s+{letter}|{letter}{_SEP}{letter})"
    nino = (
        rf"{_LEAD}{pair}{_SEP}{digit}(?:{_DIGIT_SEP}{digit}){{5}}(?!{_DIGIT_SEP}{digit})"
        rf"(?:{_SEP}{_SUFFIX})?"
    )
    named = rf"(?:(?i:{_NATO})(?![^\W_])|{_LETTER_NAME}|[A-Za-z])" if spoken else "[A-Za-z]"
    inward = rf"{digit}{_SEP}(?:(?i:double)\s+{named}|{named}{_SEP}{named})"
    postcode = (
        rf"{_LEAD}{letter}(?:{_SEP}{letter})?{_SEP}{digit}(?:{_SEP}{symbol})?{_SEP}{inward}{_TAIL}"
    )
    return re.compile(nino), re.compile(postcode)


@dataclass(frozen=True)
class _Pass:
    spoken: bool
    nino: re.Pattern[str]
    postcode: re.Pattern[str]


_WRITTEN: Final = _Pass(False, *_code_patterns(spoken=False))
_SPOKEN: Final = _Pass(True, *_code_patterns(spoken=True))
_LOOSE_LETTER = rf"(?:[A-Z]{{2}}|[A-Za-z]{_FOR}|(?i:{_NATO})|{_ZERO})(?![^\W_])"
_LOOSE_NINO_RE: Final = re.compile(
    rf"(?:{_LOOSE_LETTER}{_SEP}){{0,2}}(?:\d|{_ZERO})(?:{_LOOSE_SEP}(?:\d|{_ZERO})){{5,29}}"
    rf"(?!{_LOOSE_SEP}\d)(?:{_SEP}{_SUFFIX})?"
)
_UPPER_POSTCODE_RE: Final = re.compile(
    rf"{_LEAD}[A-Z]{{1,2}}\d[A-Z\d]?\s{{0,2}}\d[A-Z]{{2}}{_TAIL}"
)
_ZIP = r"\d(?:[ \-]?\d){4}(?:(?:\s?-\s?|\s+(?i:dash)\s+|\s?)\d(?:[ \-]?\d){3})?(?![ \-]?\d)"
_ZIP_RE: Final = re.compile(rf"(?<!\d)(?<!\d[ \-]){_ZIP}")
_STATE_CODES = (
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ "
    "NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC"
)
_STATE_NAMES = (
    r"Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida|Georgia"
    r"|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Massachusetts"
    r"|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|New\s+Hampshire"
    r"|New\s+Jersey|New\s+Mexico|New\s+York|North\s+Carolina|North\s+Dakota|Ohio|Oklahoma"
    r"|Oregon|Pennsylvania|Rhode\s+Island|South\s+Carolina|South\s+Dakota|Tennessee|Texas|Utah"
    r"|Vermont|Virginia|Washington|West\s+Virginia|Wisconsin|Wyoming|District\s+of\s+Columbia"
)
_STATE_ZIP_RE: Final = re.compile(
    rf"{_LEAD}(?:{'|'.join(_STATE_CODES.split())}|{_STATE_NAMES}){_TAIL}\s{{0,2}},?\s{{1,2}}{_ZIP}"
)
_NINO_KEYWORD_RE: Final = re.compile(
    rf"{_WORD_LEAD}(?:national\s+insurance|n\.?\s?i\.?\s+(?:number|no(?![^\W\d_]))"
    r"|nino(?![^\W\d_]))"
)
_POSTCODE_KEYWORD_RE: Final = re.compile(rf"{_WORD_LEAD}(?:post\s?code|postal\s+code)")
_ZIP_KEYWORD_RE: Final = re.compile(rf"{_WORD_LEAD}zip(?:\s?code)?(?![^\W\d_])")
_DOUBLE_RE: Final = re.compile(r"(?i:double)\s+(\S)")
_SPELLED_RE: Final = re.compile(rf"([A-Za-z]){_FOR_WORD}")
_NATO_RE: Final = re.compile(rf"{_WORD_LEAD}(?i:{_NATO})(?![^\W_])")
_LETTER_NAME_RE: Final = re.compile(rf"{_WORD_LEAD}{_LETTER_NAME}")
_ZERO_RE: Final = re.compile(rf"{_LEAD}{_ZERO}")
_NOT_ALNUM_RE: Final = re.compile(r"[\W_]+")
_TOKEN_RE: Final = re.compile(r"\S+")
_KEYWORD_TOKENS: Final = 6
_NINO_LEN: Final = 9
_INWARD_LEN: Final = 3
_EDGE: Final = ",;:.-/!?…()\"'"

type _Found = tuple[int, int, PiiType, Detector]


def keyword_before(keywords: Sequence[int], starts: Sequence[int], position: int) -> bool:
    """True if a keyword starts at most six tokens before `position` (both sorted offsets)."""
    index = bisect_right(keywords, position - 1) - 1
    if index < 0:
        return False
    here = bisect_right(starts, position) - 1
    return here - (bisect_right(starts, keywords[index]) - 1) <= _KEYWORD_TOKENS


def piece_spans(
    text: str,
    bounds: tuple[int, int],
    blockers: Sequence[Ranged],
    kind: PiiType,
    detector: Detector,
) -> list[Span]:
    """`bounds` cut around `blockers`; each part without edge spaces and punctuation."""
    spans: list[Span] = []
    for part in cut_around(*bounds, blockers):
        begin, finish = part
        while begin < finish and (text[begin].isspace() or text[begin] in _EDGE):
            begin += 1
        while finish > begin and (text[finish - 1].isspace() or text[finish - 1] in _EDGE):
            finish -= 1
        if begin < finish:
            spans.append(Span(begin, finish, kind, detector))
    return spans


def _compact(found: str, *, spoken: bool) -> str:
    """Letters and digits only, `double X` as `XX`, `C for Charlie`, `Charlie` and `cee` as `C`, a
    spoken `oh` as `0`."""
    found = _SPELLED_RE.sub(r"\1", found)
    if spoken:
        found = _NATO_RE.sub(lambda word: word.group()[0], found)
        found = _LETTER_NAME_RE.sub(lambda word: _LETTER_NAMES[word.group().lower()], found)
    found = _DOUBLE_RE.sub(r"\1\1", found)
    if spoken:
        found = _ZERO_RE.sub("0", found)
    return _NOT_ALNUM_RE.sub("", found).upper()


def _nino_ok(found: str, *, spoken: bool) -> bool:
    compact = _compact(found, spoken=spoken)
    return len(compact) == _NINO_LEN and nino_valid(compact[:2].replace("0", "O") + compact[2:])


def _outward_variants(outward: str) -> list[str]:
    """The outward code with each `0` that may be a spoken `O` read both ways (at most 8)."""
    head, tail = outward[0].replace("0", "O"), outward[1:]
    zeros = [index for index, char in enumerate(tail) if char == "0"]
    variants: list[str] = []
    for picks in product("0O", repeat=len(zeros)):
        chars = list(tail)
        for index, pick in zip(zeros, picks, strict=True):
            chars[index] = pick
        variants.append(head + "".join(chars))
    return variants


def _postcode_ok(found: str, *, spoken: bool) -> bool:
    """True if `found` (a postcode match) is a UK postcode, a `0` read as `O` where needed."""
    compact = _compact(found, spoken=spoken)
    inward = compact[-_INWARD_LEN:]
    return any(
        postcode_valid(outward + inward) for outward in _outward_variants(compact[:-_INWARD_LEN])
    )


def postcode_end(text: str, position: int) -> int | None:
    """The end of a postcode (written or spoken, number-normalized copy) at `position`, or None."""
    found = _SPOKEN.postcode.match(text, position)
    return found.end() if found is not None and _postcode_ok(found.group(), spoken=True) else None


def _keyword_offsets(pattern: re.Pattern[str], folded: str) -> list[int]:
    return [match.start() for match in pattern.finditer(folded)]


def _nino_found(
    text: str, keywords: Sequence[int], starts: Sequence[int], shapes: _Pass
) -> list[_Found]:
    found: list[_Found] = []
    for match in shapes.nino.finditer(text):
        near = keyword_before(keywords, starts, match.start())
        if near or _nino_ok(match.group(), spoken=shapes.spoken):
            detector = Detector.CONTEXT if near else Detector.REGEX
            found.append((match.start(), match.end(), PiiType.NINO, detector))
    return found


def _loose_ninos(text: str, keywords: Sequence[int], starts: Sequence[int]) -> list[_Found]:
    """Six or more digits (with or without letters) starting within six tokens after an NI
    keyword (spoken pass): over-mask rather than leak."""
    found: list[_Found] = []
    for keyword in keywords:
        first = bisect_right(starts, keyword)
        for start in starts[first : first + _KEYWORD_TOKENS]:
            match = _LOOSE_NINO_RE.match(text, start)
            if match is not None:
                found.append((match.start(), match.end(), PiiType.NINO, Detector.CONTEXT))
                break
    return found


def _state_zips(text: str) -> list[_Found]:
    """A US state (`IL`, upper case, or `Illinois`) then a ZIP code (spoken pass)."""
    return [
        (match.start(), match.end(), PiiType.POSTCODE, Detector.REGEX)
        for match in _STATE_ZIP_RE.finditer(text)
    ]


def _found(text: str, shapes: _Pass) -> list[_Found]:
    """Every code of one pass in `text` (offsets of that copy)."""
    folded = en_casefold(text)
    starts = [match.start() for match in _TOKEN_RE.finditer(text)]
    nino_keywords = _keyword_offsets(_NINO_KEYWORD_RE, folded)
    found = _nino_found(text, nino_keywords, starts, shapes)
    postcode_keywords = _keyword_offsets(_POSTCODE_KEYWORD_RE, folded)
    found += [
        (match.start(), match.end(), PiiType.POSTCODE, Detector.CONTEXT)
        for match in shapes.postcode.finditer(text)
        if keyword_before(postcode_keywords, starts, match.start())
        and _postcode_ok(match.group(), spoken=shapes.spoken)
    ]
    if not shapes.spoken:
        return found + [
            (match.start(), match.end(), PiiType.POSTCODE, Detector.REGEX)
            for match in _UPPER_POSTCODE_RE.finditer(text)
            if postcode_valid(match.group())
        ]
    zip_keywords = _keyword_offsets(_ZIP_KEYWORD_RE, folded)
    found += [
        (match.start(), match.end(), PiiType.POSTCODE, Detector.CONTEXT)
        for match in _ZIP_RE.finditer(text)
        if keyword_before(zip_keywords, starts, match.start())
    ]
    return found + _loose_ninos(text, nino_keywords, starts) + _state_zips(text)


def _swallows(start: int, end: int, protected: Sequence[Ranged]) -> bool:
    """True if `[start, end)` overlaps a protected span that reaches outside it."""
    return any(
        item.start < end and start < item.end and (item.start < start or item.end > end)
        for item in protected
    )


def code_spans(norm: Normalized, taken: Sequence[Span], protected: Sequence[Ranged]) -> list[Span]:
    """NI number, postcode and ZIP spans (raw offsets) cut around `taken`, never overlapping.

    `norm` is the number-normalized copy of the text; the written pass makes its own copy.
    """
    spans: list[Span] = []
    blocked, guard = Blockers(taken), Blockers(protected)
    passes = ((normalize_numbers(norm.raw, words=False), _WRITTEN), (norm, _SPOKEN))
    for copy, shapes in passes:
        for first, last, kind, detector in _found(copy.text, shapes):
            start, end = copy.to_raw(first, last)
            if not _swallows(start, end, guard.within(start, end)):
                found = piece_spans(
                    copy.raw, (start, end), blocked.within(start, end), kind, detector
                )
                blocked.add(found)
                spans += found
    return spans
