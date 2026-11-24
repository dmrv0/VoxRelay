"""Person names in English speech: patterns, spelled names, LLM-output filtering and occurrences.

Names are masked part by part (`Oliver Brandt` gives `[NAME] [NAME]`), at every occurrence, with
an English fold (`name_fold`: casefold, accented letters as their base letter, every apostrophe
as `'`; lengths are kept, so offsets stay valid; the pack's `fold` is the same function). An
occurrence starts at a word start and ends at a non-letter or the end of the text, so a
possessive stays outside (`[NAME]'s`); apostrophes inside are optional (`O'Brien` finds
`OBrien`) and a name of three or more letters finds its plural (`the Smiths`). A name occurrence
overlapping an excluded (deterministic) span is dropped. STT capitalises names, so every pattern
wants a capitalised name that is not on `NOT_NAMES` (calendar words, titles, pronouns, sentence
starters, adjectives).

Patterns come in two strengths. Strong (masked wherever the name occurs): `my name is X`,
`name's X`, `surname (is) X`, `first|last name (is) X` (fillers and punctuation may follow the cue
or stand between name parts: `my name is, uh, Kevin uh Smith`; `Smith, John Smith` repeats the
name; after `my name is` and `name's` a lower-case run counts too, up to a function word), a
title before the name (`Mr`, `Dr.`, `Madam`, ...), `X speaking` (then punctuation or
`how|from|here`), `speaking|talk(ing) with|to X`, `call me X`, a relation word after a
possessive (`my wife X`, `our son X`, `her mother-in-law X`, `my colleague, X`),
`it's X from|here|calling|speaking` and `this is X` either at a sentence start or followed by
punctuation or `speaking|calling|from|here|with|at|on`. Weak (that occurrence only, unless a
strong pattern or the LLM also named it): `I'm X`, `I am X`, `it's X`, `this is X` elsewhere,
and `hi|hello|hey|bye|thanks|thank you|cheers, X`. Up to three capitalised words follow a trigger
(`Mary Ann Okafor`); a hyphen or apostrophe name (`Smith-Jones`, `O'Brien`) gives the whole and its
parts, and a name with a `NOT_NAMES` part is no name.

Spelled names are weak hits too: three or more single letters (`H A R T L E Y`, `H-A-R-T`,
`B E double N E double T`) right after a cue (`spell...`, `that's`, `it's`, `that is`, `it is`)
or a pattern name, and any `L as in Word` item (NATO-style spelling, a cue of its own). A run of
plain letters is one hit; an `as in` item gives the letter and the code word as two hits (the
code word gives its letter away).

Every weak hit is a whole word or a run of single letters, so it either equals an occurrence of a
strong name (same fold, the masker drops it) or overlaps none: a weak hit on an occurrence of a
strong name in another spelling (`I'm OBrien` after `my name is O'Brien`) is dropped here, so the
engine never sees two masks on one character. Names whose letters are also English words
(`COMMON_WORD_NAMES`: `Will`, `Mark`) match capitalised occurrences only, so `I will` stays. A
calendar word (`May`, `June`) is a name only next to a title (`Mrs May`) or another masked name
part (`May Brandt`), or addressed (`Thanks, May`; `May,` at a turn start); a pattern takes a month
only right before a name (`April Ludgate`). LLM output loses words that are no names (`family`,
`Jr`, `and`); a particle (`van`, `bin`) is kept inside its compound (`van der Berg`), not on its
own.

Patterns and names are matched on the detection copy of the text (whitespace variants and format
characters folded, see `voxrelay.pii.normalize`) and mapped back to raw offsets. Every regex is
bounded or anchored at a word start: a 100,000-letter token costs linear time. Nothing is cached.
"""

import re
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from itertools import accumulate
from typing import Final

from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.model import Detector, Patterns, PiiType, Span, WeakHit
from voxrelay.pii.normalize import CF_CHARS, Normalized
from voxrelay.pii.text import en_accent_fold

HONORIFICS: Final[frozenset[str]] = frozenset(
    {
        *("mr", "mrs", "ms", "miss", "mx", "dr", "sir", "madam", "mister", "doctor"),
        *("professor", "prof", "dame", "lord", "lady", "madame", "ma'am"),
    }
)
_CALENDAR_WORDS: Final = frozenset(
    {
        *("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"),
        *("january", "february", "march", "april", "may", "june", "july", "august"),
        *("september", "october", "november", "december"),
        *("today", "tomorrow", "tonight", "yesterday"),
    }
)
_COMMON_STARTERS: Final = (
    "i i'll i've i'd i'm me my mine you your yours he him his she her hers it its we us our they "
    "them their the a an this that these those some any all every each no not nope yes yeah yep "
    "and but or so because if then also just actually well oh um uh er erm hmm ah ok okay right "
    "alright sure fine great good nice lovely perfect hello hi hey bye goodbye thanks thank cheers "
    "please sorry welcome what when where who why how which here there now later soon noon midday "
    "midnight morning afternoon evening speaking calling ringing phoning looking trying going "
    "wondering waiting afraid glad happy sad tired busy free available interested unable able "
    "still really very never always back done ready new unhappy confused worried concerned about "
    "from with on at in for to of by customer customers service services support team department "
    "sales billing accounts account bank help desk reception manager agent advisor adviser "
    "operator company office home everyone everybody someone somebody nobody people double triple "
    "id pin uk usa tv name phone email card number postcode address"
)
NOT_NAMES: Final[frozenset[str]] = frozenset(
    {*_CALENDAR_WORDS, *HONORIFICS, *_COMMON_STARTERS.split()}
)
COMMON_WORD_NAMES: Final[frozenset[str]] = frozenset(
    (
        "will may mark bill grace hope rose frank june april august faith joy art pat sue rob "
        "jack bob max ray dawn summer amber ruby dean drew gene guy hunter ivy jay jean lily miles "
        "neil nick penny rich sandy skip stone taylor victor wade ward chase chance carol cliff "
        "dale don earl fern gale glen gus heath holly iris jade jasmine lance lee lou mason ned "
        "norm ollie page pearl pierce reed rocky rusty sage sherry sky ted terry tom trinity "
        "violet warren wes wren autumn basil bud buck chip clay cole crystal destiny forest "
        "heather hazel"
    ).split()
)

_MONTHS: Final = frozenset(
    {
        *("january", "february", "march", "april", "may", "june", "july", "august"),
        *("september", "october", "november", "december"),
    }
)
# Words a lower-case name after `my name is` never is: a run of them ends there.
_LOWER_STOPS: Final = frozenset(
    (
        "is am are was were be been being not isn't wasn't on in at to of for as by and or nor "
        "but with without from under over into than then spelled spelt spelling written wrong "
        "incorrect correct different same missing listed down there still also just really "
        "actually can could would should shall might must do does did done have has had need "
        "needs want wants wanted got get like called call ask asked asking said says say "
        "mentioned changed change showing shown printed above below too either neither quite "
        "pretty rather kind sort bit hard easy long short unusual common difficult tricky weird "
        "funny odd strange complicated simple unique foreign familiar known unknown important "
        "private confidential already currently probably definitely misspelled booked"
    ).split()
)
# What the LLM may put next to a name that is no name (`the Smith family`, `Kevin Smith Jr`).
_NOT_NAME_PARTS: Final = frozenset(
    (
        "family families household team jr jnr sr snr junior senior ii iii iv and or the of a an "
        "to in at on by for with from is it my me we us he she you kids children parents wife "
        "husband son daughter mum mom dad brother sister customer customers client account "
        "company ltd inc llc plc corp group office residence estate house home caller"
    ).split()
)
# Name particles: part of a compound (`van der Berg`), a name of their own only when the LLM gave
# nothing else or nothing after them (`Thanh Le`).
_PARTICLES: Final = frozenset(
    "van von der den de del della da das dos du di la le bin ibn bint ter ten".split()
)
_FILLERS: Final = "uh|um|uhm|er|erm|hmm|ah|eh"

_APOSTROPHES: Final = "'\u2019\u02bc\u00b4`"
_APOS: Final = f"[{_APOSTROPHES}]"
_TO_STRAIGHT: Final = str.maketrans(_APOSTROPHES, "'" * len(_APOSTROPHES))
_L: Final = r"[^\W\d_\u02bc]"  # a letter (U+02BC is an apostrophe here)
_W: Final = rf"((?:{_L}'(?={_L}{{2}}))?{_L}{{2,}}(?:-{_L}{{2,}})*)"
# Between name words: space, or a filler with commas around it (`Kevin, uh, Smith`).
_GAP: Final = rf"(?:,?\s+(?:{_FILLERS})(?![\w'-]),?)?\s+"
_RUN: Final = rf"{_W}(?:{_GAP}{_W}(?:{_GAP}{_W})?)?"
# After a name cue: punctuation, space and up to two fillers (`my name is, uh, Kevin`).
_SEPS: Final = r"[\s,.:;\u2026-]{1,8}"
_LEAD: Final = rf"{_SEPS}(?:(?:{_FILLERS}){_SEPS}){{0,2}}"
_CUE: Final = (
    r"\b(?:(?:(?:first|last|middle|family|maiden)\s+name|surname)(?:'s|\s+is)?"
    r"|name(?:'s|\s+is))"
)
_TITLES: Final = "mrs|mr|ms|miss|mx|dr|sir|madam|madame|mister|doctor|professor|prof|dame|lord|lady"
_RELATIONS: Final = (
    "wife|husband|partner|spouse|fiance|fiancee|boyfriend|girlfriend|son|daughter|child|kid"
    "|mum|mom|mother|dad|father|brother|sister|grandson|granddaughter|grandmother|grandfather"
    "|grandma|grandpa|nan|uncle|aunt|auntie|cousin|nephew|niece|friend|colleague|boss|manager"
    "|neighbour|neighbor|flatmate|roommate|carer|landlord|landlady|tenant"
)
_NAME_CUE: Final = re.compile(rf"{_CUE}{_LEAD}{_RUN}")
_LOWER_CUE: Final = re.compile(rf"\b(?:my\s+name(?:'s|\s+is)|name's){_LEAD}{_RUN}")
_REPEAT: Final = re.compile(rf",\s+{_RUN}")  # `Smith, John Smith`
_STRONG: Final = (
    re.compile(rf"\b(?:{_TITLES})\b\.?\s+{_RUN}"),
    re.compile(rf"\b(?:speak|speaking|spoke|spoken|talk|talking|talked)\s+(?:with|to)\s+{_RUN}"),
    re.compile(rf"\bcall\s+me\s+{_RUN}"),
    re.compile(rf"\b(?:my|our|his|her|their|your)\s+(?:{_RELATIONS})s?(?:-in-law)?,?\s+{_RUN}"),
)
_SPEAKING: Final = re.compile(
    rf"(?<![\w'-])(?:{_W}\s+)?{_W}\s+speaking\b(?=\s*(?:[,.!?;:]|\Z)|\s+(?:how|from|here)\b)"
)
_THIS_IS: Final = re.compile(rf"\bthis\s+is\s+{_RUN}")
_ITS: Final = re.compile(rf"\bit's\s+{_RUN}")
_WEAK: Final = (
    re.compile(rf"\bi(?:'m|\s+am)\s+{_RUN}"),
    re.compile(rf"\b(?:hi|hello|hey|bye|goodbye|thanks|thank\s+you|cheers),?\s+{_RUN}"),
)
_THIS_IS_AFTER: Final = re.compile(
    r"\s*(?:[,.!?;:]|\Z)|\s+(?:speaking|calling|from|here|with|at|on)\b"
)
_ITS_AFTER: Final = re.compile(r"\s+(?:from|here|calling|speaking)\b")
_TURN_START: Final = re.compile(
    r"(?:\A|[.!?;:]|\b(?:hello|hi|hey|yes|yeah|morning|afternoon|evening|oh|ok|okay),?)\s*\Z"
)
_TURN_WINDOW: Final = 16

_LETTER: Final = rf"{_L}(?![\w{_APOSTROPHES}])"
_CODE: Final = rf"{_L}{{2,32}}(?![\w{_APOSTROPHES}])"
_ITEM: Final = (
    rf"(?:double|triple)\s{{1,3}}{_LETTER}|({_LETTER})(?:\s{{1,3}}as\s{{1,3}}in\s{{1,3}}({_CODE}))?"
)
_SPELLED: Final = re.compile(rf"(?<![\w{_APOSTROPHES}])(?:{_ITEM})(?:[\s,.\-]{{1,4}}(?:{_ITEM}))*")
_ITEM_RE: Final = re.compile(_ITEM)
_CUE_RE: Final = re.compile(r"\b(?:spell(?:s|ed|ing)?|spelt|that'?s|that\s+is|it's|it\s+is)\b")
_WINDOW_WORD_RE: Final = re.compile(rf"{_L}{{2,64}}")
_CUE_WINDOW: Final = 40
_MIN_LETTERS: Final = 3

_POSSESSIVE_RE: Final = re.compile(rf"{_APOS}[sS]\Z")
_BEFORE_WORD_RE: Final = re.compile(r"([^\W\d_]{1,32})\.?\s+\Z")
_CF_DROP: Final = {ord(char): None for char in CF_CHARS}
_SPACE_BEFORE_RE: Final = re.compile(r"\s+\Z")
_SPACE_AFTER_RE: Final = re.compile(r"\s{1,40}")
_NEIGHBOUR_CHARS: Final = 40
_GREETING_RE: Final = re.compile(
    r"(?<![^\W\d_])(?:thanks|thank\s+you|hi|hello|hey|bye|goodbye|cheers)[,!]?\s+\Z"
)
_PLURAL_MIN: Final = 3
_MIN_PART: Final = 2
_MAX_PART: Final = 64
_BAD_CHARS: Final = frozenset("[]@")

_Hit = tuple[int, int, str]


def name_fold(text: str) -> str:
    """`en_accent_fold` with every apostrophe as `'`; the length of `text` is kept.

    The one fold for name keys: the pack's `fold` is this function, so the masker's dedupe of
    weak hits agrees with the occurrences `name_spans` finds.
    """
    return en_accent_fold(text).translate(_TO_STRAIGHT)


_fold = name_fold


def _letter(char: str) -> bool:
    """A letter of a word; apostrophes (U+02BC is a letter to Unicode) end the word."""
    return char.isalpha() and char not in _APOSTROPHES


def _pieces(word: str) -> list[tuple[int, int]]:
    """`(start, end)` of every run of letters in `word` (`Smith-Jones` gives two)."""
    pieces: list[tuple[int, int]] = []
    start = -1
    for index, char in enumerate(f"{word} "):
        if _letter(char) and start == -1:
            start = index
        elif not _letter(char) and start != -1:
            pieces.append((start, index))
            start = -1
    return pieces


def _name_part(part: str) -> bool:
    """A run of letters a pattern may take as a name part: its length, not on `NOT_NAMES`."""
    return _MIN_PART <= len(part) <= _MAX_PART and _fold(part) not in NOT_NAMES


def _name_word(word: str) -> bool:
    """A captured word is a name if every part of 2+ letters may be one (`Smith-And` is not)."""
    parts = [word[start:end] for start, end in _pieces(word)]
    longer = [part for part in parts if len(part) >= _MIN_PART]
    return _fold(word) not in NOT_NAMES and all(_name_part(part) for part in longer)


def _groups(match: re.Match[str], clean: str, *, last_first: bool = False) -> list[_Hit]:
    """`(start, end, word)` of the capitalised name words of a match, in text order.

    Words are read from the trigger on (or from the end for `X speaking`); the first word that is
    not capitalised ends the name, a `NOT_NAMES` word is skipped (`my name is Dr Okafor`), except
    a month right before a name word (`April Ludgate`; `name_spans` masks it only there).
    """
    order = range(1, match.re.groups + 1)
    words: list[_Hit] = []
    for group in reversed(order) if last_first else order:
        start, end = match.span(group)
        if start == -1 or not clean[start].isupper():
            break
        words.append((start, end, clean[start:end]))
    words.sort()
    return [
        hit for index, hit in enumerate(words) if _name_word(hit[2]) or _month_first(words, index)
    ]


def _month_first(words: Sequence[_Hit], index: int) -> bool:
    """A month name whose next word in the run is a name word (`April Ludgate`)."""
    following = words[index + 1 : index + 2]
    return _fold(words[index][2]) in _MONTHS and any(_name_word(hit[2]) for hit in following)


def _lower_groups(match: re.Match[str], clean: str) -> list[_Hit]:
    """`my name's john smith`: the words after the cue in any case, up to a function word."""
    found: list[_Hit] = []
    for group in range(1, match.re.groups + 1):
        start, end = match.span(group)
        word = clean[start:end]
        if start == -1 or _fold(word) in _LOWER_STOPS or not _name_word(word):
            break
        found.append((start, end, word))
    return found


def _repeated(found: Sequence[_Hit], clean: str, folded: str, end: int) -> list[_Hit]:
    """`the name is Smith, John Smith`: the run after the comma, if it repeats a name word."""
    again = _REPEAT.match(folded, end)
    if again is None or not found:
        return []
    more = _groups(again, clean)
    keys = {_fold(word) for _, _, word in found}
    return more if any(_fold(word) in keys for _, _, word in more) else []


def _cue_words(clean: str, folded: str) -> tuple[list[_Hit], list[_Hit]]:
    """`my name is X`, `last name X` and the like: strong words, and weak lower-case words that
    are also English words (`my name is will`: that occurrence only)."""
    strong: list[_Hit] = []
    weak: list[_Hit] = []
    for match in _NAME_CUE.finditer(folded):
        found = _groups(match, clean)
        strong += [*found, *_repeated(found, clean, folded, match.end())]
    for match in _LOWER_CUE.finditer(folded):
        for hit in _lower_groups(match, clean):
            (weak if _fold(hit[2]) in COMMON_WORD_NAMES else strong).append(hit)
    return strong, weak


def _strong_this_is(folded: str, start: int, end: int) -> bool:
    """`this is X` at a sentence or turn start, or followed by punctuation or `speaking`..."""
    if _THIS_IS_AFTER.match(folded, end):
        return True
    return _TURN_START.search(folded, max(0, start - _TURN_WINDOW), start) is not None


def _conditional(clean: str, folded: str) -> tuple[list[_Hit], list[_Hit]]:
    """`this is X` and `it's X`: strong in their strong contexts, weak elsewhere."""
    strong: list[_Hit] = []
    weak: list[_Hit] = []
    for match in _THIS_IS.finditer(folded):
        found = _groups(match, clean)
        if found:
            is_strong = _strong_this_is(folded, match.start(), found[-1][1])
            (strong if is_strong else weak).extend(found)
    for match in _ITS.finditer(folded):
        found = _groups(match, clean)
        if found:
            (strong if _ITS_AFTER.match(folded, found[-1][1]) else weak).extend(found)
    return strong, weak


def _pattern_words(clean: str, folded: str) -> tuple[list[_Hit], list[_Hit]]:
    """Every strong and every weak pattern word, as `(start, end, word)` in text order."""
    strong, weak = _cue_words(clean, folded)
    strong += [
        hit for pattern in _STRONG for m in pattern.finditer(folded) for hit in _groups(m, clean)
    ]
    strong += [
        hit for m in _SPEAKING.finditer(folded) for hit in _groups(m, clean, last_first=True)
    ]
    weak += [
        hit for pattern in _WEAK for m in pattern.finditer(folded) for hit in _groups(m, clean)
    ]
    more_strong, more_weak = _conditional(clean, folded)
    return sorted([*strong, *more_strong]), sorted([*weak, *more_weak])


def _forms(word: str) -> list[str]:
    """A pattern word and, for `Smith-Jones` or `O'Brien`, each of its name parts."""
    parts = [word[start:end] for start, end in _pieces(word)]
    named = [part for part in parts if _name_part(part)]
    return [word, *named] if parts != [word] else [word]


def _weak_parts(hits: Iterable[_Hit]) -> list[_Hit]:
    """Weak words as runs of letters, each its own hit (`Smith-Jones` gives two)."""
    return [
        (start + piece_start, start + piece_end, word[piece_start:piece_end])
        for start, _, word in hits
        for piece_start, piece_end in _pieces(word)
        if _name_part(word[piece_start:piece_end])
    ]


def _cued(folded: str, start: int, names: frozenset[str]) -> bool:
    """A spelling cue or a pattern name in the few words before `start`."""
    window = folded[max(0, start - _CUE_WINDOW) : start]
    if _CUE_RE.search(window):
        return True
    return any(word in names for word in _WINDOW_WORD_RE.findall(window))


def _run_hits(clean: str, folded: str, start: int, end: int) -> tuple[list[_Hit], int, bool]:
    """The hits of one spelled run, its number of letters and whether it has an `as in` item."""
    hits: list[_Hit] = []
    plain: list[int] = []  # start and end of the current run of plain letters
    letters = 0
    coded = False
    for item in _ITEM_RE.finditer(folded, start, end):
        letters += 1
        if item.start(2) == -1:
            plain = [plain[0] if plain else item.start(), item.end()]
            continue
        coded = True
        if plain:
            hits.append((plain[0], plain[1], clean[plain[0] : plain[1]]))
            plain = []
        code = clean[item.start(2) : item.end(2)]
        hits.append((item.start(1), item.end(1), clean[item.start(1) : item.end(1)]))
        hits.extend(
            (item.start(2) + a, item.start(2) + b, code[a:b]) for a, b in _pieces(code) if b - a > 1
        )
    if plain:
        hits.append((plain[0], plain[1], clean[plain[0] : plain[1]]))
    return hits, letters, coded


def _spelled(clean: str, folded: str, names: frozenset[str]) -> list[_Hit]:
    """Spelled-out names: an `as in` run, or 3+ letters after a cue or a pattern name."""
    found: list[_Hit] = []
    for run in _SPELLED.finditer(folded):
        hits, letters, coded = _run_hits(clean, folded, *run.span())
        if coded or (letters >= _MIN_LETTERS and _cued(folded, run.start(), names)):
            found.extend(hits)
    return found


def _unique_names(words: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    names: list[str] = []
    for word in words:
        key = _fold(word)
        if key not in seen:
            seen.add(key)
            names.append(word)
    return tuple(names)


def find_patterns(text: str) -> Patterns:
    """The names `text` introduces with a pattern: strong ones apart from the weak hits.

    The weak hits are the weak pattern names and the spelled names, each with its offsets in
    `text`; the patterns run on the detection copy (`Oli\u200bver` is `Oliver`).
    """
    norm = normalize_numbers(text, words=False)
    clean = norm.text
    folded = _fold(clean)
    strong_words, weak_words = _pattern_words(clean, folded)
    strong = _unique_names(form for _, _, word in strong_words for form in _forms(word))
    weak = _weak_parts(weak_words)
    keys = frozenset(_fold(name) for name in (*strong, *(word for _, _, word in weak)))
    spelled = _spelled(clean, folded, keys)
    unique = {
        (start, end): name for start, end, name in _off_strong([*weak, *spelled], folded, strong)
    }
    hits = [WeakHit(name, *norm.to_raw(start, end)) for (start, end), name in unique.items()]
    return Patterns(strong, tuple(sorted(hits, key=lambda hit: hit.start)))


def _off_strong(hits: Sequence[_Hit], folded: str, strong: Sequence[str]) -> list[_Hit]:
    """The weak hits that do not lie on an occurrence of a strong name in another spelling.

    The masker drops a weak hit by its fold alone (`I'm Oliver` after `my name is Oliver`); a
    variant (`I'm OBrien` after `my name is O'Brien`) would overlap the strong occurrence.
    """
    keys = {_fold(name) for name in strong}
    spans = sorted(span for key in keys for span in _occurrences(folded, key))
    starts = [start for start, _ in spans]
    reach = list(accumulate((end for _, end in spans), max))  # the furthest end so far
    return [hit for hit in hits if _fold(hit[2]) in keys or not _on_any(hit, starts, reach)]


def _on_any(hit: _Hit, starts: Sequence[int], reach: Sequence[int]) -> bool:
    """True if the hit overlaps an occurrence: one that starts before it ends reaches past its
    start (`starts` sorted, `reach[i]` the furthest end of the first `i + 1` occurrences)."""
    before = bisect_right(starts, hit[1] - 1)
    return before > 0 and reach[before - 1] > hit[0]


def pattern_names(text: str) -> tuple[str, ...]:
    """The strong pattern names of `text` (`my name is`, titles, `X speaking`, ...)."""
    return find_patterns(text).strong


def _usable_part(part: str) -> bool:
    return (
        _MIN_PART <= len(part) <= _MAX_PART
        and any(char.isalpha() for char in part)
        and not any(char.isdigit() or char in _BAD_CHARS for char in part)
        and _fold(part) not in HONORIFICS
    )


def _llm_forms(part: str) -> list[str]:
    """What one whitespace-separated piece of LLM output stands for: the name, its parts."""
    if any(char in _BAD_CHARS for char in part):
        return []
    whole = _edge_stripped(_POSSESSIVE_RE.sub("", _edge_stripped(part)))
    pieces = [whole[start:end] for start, end in _pieces(whole)]
    forms = [whole, *pieces] if len(pieces) > 1 else [whole]
    return [form for form in forms if _usable_part(form)]


def _edge_stripped(text: str) -> str:
    """`text` without the non-alphanumeric characters at both ends (a loop: linear time)."""
    start, end = 0, len(text)
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    return text[start:end]


def _particle(word: str) -> bool:
    return _fold(_edge_stripped(word)) in _PARTICLES


def _compound(words: Sequence[str]) -> list[str]:
    """`van der Berg` from the words from a particle on (`words[0]`): the particles and the first
    other word; nothing if no usable word ends the run (`bin 42`, `van der`)."""
    run: list[str] = []
    for word in words:
        forms = _llm_forms(word)
        if not forms:
            return []
        run.append(forms[0])
        if not _particle(forms[0]):
            return [" ".join(run)]
    return []


def _candidate_names(candidate: str) -> list[str]:
    """The names in one piece of LLM output: no word that is no name, a particle followed by
    another word only inside its compound (`Ahmed bin Rashid` gives `Ahmed`, `bin Rashid`,
    `Rashid`)."""
    words = candidate.split()
    names: list[str] = []
    for index, word in enumerate(words):
        if _fold(_edge_stripped(word)) in _NOT_NAME_PARTS:
            continue
        if 0 < len(words) - 1 - index and _particle(word):
            if index == 0 or not _particle(words[index - 1]):
                names += _compound(words[index:])
            continue
        names += _llm_forms(word)
    return names


def usable_names(candidates: Iterable[str]) -> tuple[str, ...]:
    """LLM output reduced to name parts: no titles, placeholders, digits, junk; deduplicated.

    A possessive `'s` is cut off, punctuation at both ends is stripped and a hyphen or apostrophe
    name gives the compound and its parts (`Smith-Jones`, `Smith`, `Jones`). Words that are no
    names (`family`, `Jr`, `and`) are dropped; a particle (`van`, `bin`) stays only inside its
    compound (`van der Berg`), unless it is all the LLM gave.
    """
    return _unique_names(name for candidate in candidates for name in _candidate_names(candidate))


def _key_pattern(key: str) -> re.Pattern[str]:
    """The occurrences of a folded name key in folded text.

    An occurrence starts after no letter or digit and ends before no letter. Apostrophes are
    optional between letters (`o'brien` finds `obrien`, `deandre` finds `de'andre`), a space is
    any whitespace, and a key of three or more letters that is no calendar word also finds its
    plural (`smiths`, `joneses`). A possessive `'s` stays outside.
    """
    letters = [r"\s+" if char.isspace() else re.escape(char) for char in key if char != "'"]
    plural = len(letters) >= _PLURAL_MIN and key not in _CALENDAR_WORDS
    suffix = "(?:e?s)?" if plural else ""
    return re.compile(rf"(?<![^\W_])(?:{"'?".join(letters)}){suffix}(?![^\W\d_])")


def _occurrences(folded: str, key: str) -> Iterable[tuple[int, int]]:
    return (found.span() for found in _key_pattern(key).finditer(folded))


def _free(found: Sequence[tuple[int, int]], blockers: Iterable[Span]) -> list[tuple[int, int]]:
    """The occurrences (sorted) that overlap no blocker and no occurrence kept before them.

    One walk over both sorted lists: `reach` is the furthest end of anything that starts before
    the current occurrence ends, so a text with many occurrences costs `n log n`, not `n * m`.
    """
    ordered = sorted((span.start, span.end) for span in blockers)
    kept: list[tuple[int, int]] = []
    index = 0
    reach = -1
    for start, end in found:
        while index < len(ordered) and ordered[index][0] < end:
            reach = max(reach, ordered[index][1])
            index += 1
        if reach <= start:
            kept.append((start, end))
            reach = end
    return kept


def _beside_a_name(
    text: str, word: tuple[int, int], ends: frozenset[int], starts: frozenset[int]
) -> bool:
    """True if the word (raw) follows a title, or only whitespace parts it from a masked name
    (one that ends in `ends` or starts in `starts`)."""
    start, end = word
    window = max(0, start - _NEIGHBOUR_CHARS)
    before = _BEFORE_WORD_RE.search(text, window, start)
    if before is not None and _fold(before.group(1)) in HONORIFICS:
        return True
    gap_before = _SPACE_BEFORE_RE.search(text, window, start)
    gap_after = _SPACE_AFTER_RE.match(text, end)
    return (gap_before is not None and gap_before.start() in ends) or (
        gap_after is not None and gap_after.end() in starts
    )


def _addressed(folded: str, word: tuple[int, int]) -> bool:
    """Direct address: after a greeting or thanks (`Thanks, May`), or before a comma at a turn
    start (`Okay. May, can you hear me?`)."""
    start, end = word
    if _GREETING_RE.search(folded, max(0, start - _NEIGHBOUR_CHARS), start) is not None:
        return True
    turn = _TURN_START.search(folded, max(0, start - _TURN_WINDOW), start)
    return turn is not None and folded.startswith(",", end)


def _beside_names(
    text: str, found: Sequence[tuple[int, int]], spans: Sequence[Span]
) -> list[tuple[int, int]]:
    """The calendar-word occurrences next to a title or a masked name part, or addressed."""
    names = [span for span in spans if span.type is PiiType.NAME]
    ends = frozenset(span.end for span in names)
    starts = frozenset(span.start for span in names)
    folded = _fold(text)
    return [
        word
        for word in found
        if _beside_a_name(text, word, ends, starts) or _addressed(folded, word)
    ]


def _raw_occurrences(norm: Normalized, folded: str, key: str) -> list[tuple[int, int]]:
    """Raw offsets of the occurrences; a common-word name only where it is capitalised."""
    common = key in COMMON_WORD_NAMES or key in _PARTICLES
    return [
        norm.to_raw(start, end)
        for start, end in _occurrences(folded, key)
        if not common or norm.text[start].isupper()
    ]


def name_spans(
    text: str, names: Iterable[str], detector: Detector, *, exclude: Sequence[Span]
) -> tuple[Span, ...]:
    """Every occurrence of every name, longest first; none overlaps another or `exclude`.

    Names are looked up on the detection copy and mapped back to raw offsets. A calendar word
    comes last and only counts after a title or next to a name part (`_beside_a_name`).
    """
    norm = normalize_numbers(text, words=False)
    folded = _fold(norm.text)
    keys = {_fold(name).translate(_CF_DROP) for name in names if name}
    ordered = sorted(keys, key=lambda key: (-len(key), key))
    calendar = [key for key in ordered if key in _CALENDAR_WORDS]
    taken: list[Span] = []
    for key in [key for key in ordered if key not in _CALENDAR_WORDS] + calendar:
        found = _free(_raw_occurrences(norm, folded, key), [*exclude, *taken])
        if key in _CALENDAR_WORDS:
            found = _beside_names(text, found, [*exclude, *taken])
        taken.extend(Span(start, end, PiiType.NAME, detector) for start, end in found)
    return tuple(sorted(taken))
