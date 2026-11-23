"""Written and spoken e-mail addresses in English text (pure).

Detectors, all on the detection copy of the text (see `voxrelay.pii.lang.en.numbers`), every range
mapped back to raw offsets:

- the written form `EMAIL_RE` (a literal `@`); the words glued before it are part of the local
  part, so `oliver brandt@example.com` is masked whole (it fails safe); a literal `@` between two
  words with no TLD (`anna @ example`) is an address too;
- one domain-anchored rule for everything dictated: a domain `LABEL (SEP LABEL)* SEP TLD`, where
  SEP is a dot (spaces allowed on one side) or the spoken `dot`, `period`, `point` (commas allowed
  around it), and the TLD is any 2 to 6 letters. `at` is one of the commonest English words (`at
  four`, `look at this`), so a domain only counts when something says it belongs to an address: a
  marker right before it (`@`, `at`, `at sign`, `at symbol`), a mail keyword within a few tokens
  (`email`, `e-mail`, `mail`, `address` or a provider name such as `gmail`, `outlook`, `yahoo`,
  which also counts inside the domain), or a whitespace-free token of three or more dotted parts;
- a domain whose separators are not plain attached dots must also be believable: its last word
  is a TLD-like word (`com|net|org|edu|gov|io|co|uk|us|info|biz|me|ai|app|dev`), or it has two
  labels and every separator is `dot` or an attached dot. After `period`, `point` or a spaced dot
  the TLD-like words that are also English words (`me`, `us`, `ai`, `app`, `dev`) do not count, so
  `can you point me` is no domain. A domain whose first label is a function word (`the dot com
  bubble`, `a dot com startup`) is none either; the search goes on from its next label;
- a match that is not believable as a whole is shortened label by label from the end (`example
  dot com. jolly good` is `example dot com`), and a last word that is a function word, a booking
  word or inside a protected span is never the TLD (`gmail.com. tomorrow at 4`);
- without a TLD: a marker right before a provider name, with a local part before it (`anna at
  gmail`, `anna at hotmail co uk`).

Once a domain counts, the local part is whatever up to four tokens of words, digits and number
words (a run of them counts once: `one two three` is one token) stand before the marker or the
domain, stopping at sentence punctuation, a placeholder, a mail keyword, an English function word
(`is`, `it's`, `at`, `the`, `look`, ...) or a number another detector already claimed (those count
as one token in the keyword windows). Joiners (`dot`, `underscore`, `dash`, `hyphen`, `minus`,
`plus`) and single spelled letters (`j o h n`) do not count as tokens; the whole local part is at
most 96 characters spoken, 64 written. A written local part is glued words only (a comma ends it).
`all one word`, `all lowercase` or `no spaces` right after the TLD (and `uk` after `co`) belong
to the address. A filler may follow the marker (`at, uh, gmail`), a provider may be said as two
words (`g mail`, `gee mail`, `hot mail`, `i cloud`), a TLD letter by letter (`dot c o m`, only a
TLD-like word), and a local part right after a spelling cue takes in the word before the cue
(`jsmith, that's j-s-m-i-t-h, at gmail dot com`).

It runs twice, on the copy with number words as digits (`seventy two` is one token, `72`) and on
the copy without (a TLD must stay letters), and the ranges are united.

Booking dates and times are not part of any address (`voxrelay.pii.lang.en.temporal`): the
local-part walk stops at a protected span and at a booking word. The one exception is a month or
weekday name protected on its own, which may be a name (`april at gmail dot com`): behind a marker
it is crossed when it stands right before the marker or before a joiner (`june dot smith at ...`).
An attached dot before a capitalised word or a function word (`done.Then`) is a sentence break
unless a marker precedes. Every regex is bounded or anchored at a token, so a long text costs
linear time; nothing is cached, and no text is kept in a repr or an error.
"""

import re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

from voxrelay.pii.lang.en.numbers import is_number_word, normalize_numbers
from voxrelay.pii.lang.en.temporal import is_booking_word, is_calendar_word, protected_spans
from voxrelay.pii.model import Detector, PiiType, Ranged, Span, drop_covered, overlaps
from voxrelay.pii.normalize import Normalized
from voxrelay.pii.text import en_casefold
from voxrelay.pii.validators import EMAIL_RE

_LABEL = r"[^\W_][\w-]{0,62}"
# A dot followed by a capitalised word is the next sentence, not a domain (`gmail.com. Thanks`).
_NEXT_SENTENCE = r"(?-i:(?![A-Z][a-z]))"
_SPOKEN_SEP = r",?\s+(?i:dot|period|point),?\s+"
# The spaced forms come first, so that a search for one separator finds all of it.
_SEP = rf"(?:(?:\s+\.\s*|\.\s+){_NEXT_SENTENCE}|{_SPOKEN_SEP}|\.)"
_SEP_RE: Final = re.compile(_SEP)
_STRICT_SEP_RE: Final = re.compile(r"\.|,?\s+(?i:dot),?\s+")
# A TLD said letter by letter (`c o m`) ends where no further single letter follows.
_SPELLED_TLD = r"(?:[^\W\d_]\s){1,5}[^\W\d_](?!\w)(?!\s[^\W\d_](?!\w))"
_DOMAIN_RE: Final = re.compile(
    rf"(?<![\w-]){_LABEL}(?:{_SEP}{_LABEL}){{0,7}}{_SEP}"
    rf"(?P<tld>[^\W\d_]{{2,6}}(?!\w)|{_SPELLED_TLD})"
)
_SPOKEN_WORD_RE: Final = re.compile(r"(?<![^\W\d_])(?:dot|period|point)(?![^\W\d_])")
_TLD_LIKE: Final = frozenset(
    "com net org edu gov io co uk us info biz me ai app dev".split()  # spelled out in the docstring
)
_WORD_TLDS: Final = frozenset({"me", "us", "ai", "app", "dev"})
_PROVIDERS = "gmail|googlemail|outlook|hotmail|yahoo|icloud|aol|protonmail|msn"
# A provider name said as two words (`g mail`): the first word, keyed by the label it precedes.
_SPLIT_PROVIDERS: Final = {"mail": ("g", "gee", "hot", "google", "proton"), "cloud": ("i",)}
_SPLIT_PROVIDER_RE: Final = re.compile(r"(?<![^\W\d_])(?P<first>[^\W\d_]{1,6})\s+\Z")
_SPOKEN_PROVIDERS = "|".join(
    rf"{first}\s+{label}" for label, firsts in _SPLIT_PROVIDERS.items() for first in firsts
)
_KEYWORD_RE: Final = re.compile(
    rf"(?<![^\W\d_])(?<!\[)(?:e-?mail|mail|address|{_PROVIDERS}|live)(?:e?s|ed|ing)?(?![^\W\d_])"
)
_FILLER = r"(?:uh|um|uhm|er|erm|hmm)"
_MARKER = rf"(?:(?<!\S)at(?:,?\s+(?:sign|symbol))?(?:,?\s+{_FILLER})?,?\s+|@\s*)"
_MARKER_RE: Final = re.compile(rf"{_MARKER}\Z")
_PROVIDER_RE: Final = re.compile(
    rf"{_MARKER}(?:{_PROVIDERS}|{_SPOKEN_PROVIDERS})"
    r"(?:\s+(?:com|net|org|edu|gov|io|co|uk|info|biz)){0,3}"
    r"(?![^\W\d_])"
)
_AT_LABEL_RE: Final = re.compile(
    rf"(?<![@\w.%+'-])[\w.%+'-]{{1,64}}\s?@\s?(?=[\w-]*[^\W\d_]){_LABEL}"
)
_GLUED_RE: Final = re.compile(r"[\w-]+(?:\.[\w-]+){2,}")
_LOCAL_RE: Final = re.compile(r"[\w.%+'\u2019-]*[\w%+'\u2019-]")
_TOKEN_RE: Final = re.compile(r"\S+")
_LAST_WORD_RE: Final = re.compile(r"[^\W\d_]+\Z")
_FIRST_LABEL_RE: Final = re.compile(r"[\w-]{1,63}")
_ATTACHED_DOT_RE: Final = re.compile(r"\.(?P<next>[^\W\d_][\w-]*)")
_CAPITALISED_RE: Final = re.compile(r"[A-Z][a-z]")
_WRITTEN_TAIL_RE: Final = re.compile(r"(?:\.\s+|\s+\.\s+)(?P<tld>[^\W\d_]+)\Z")
_UK_RE: Final = re.compile(r",?\s+uk(?![\w])")
_UK_SECONDS: Final = frozenset("co ac org gov ltd plc net sch nhs me".split())
_TAIL_RE: Final = re.compile(
    r",?\s+(?:all\s+(?:one\s+word|lower\s?case|small\s+letters)|one\s+word|no\s+spaces"
    r"|lower\s?case)(?![^\W\d_])"
)
_JOINERS: Final = frozenset({"dot", "underscore", "dash", "hyphen", "minus", "plus", "_", "-", "+"})
_NUMERIC: Final = frozenset({"oh", "double", "triple"})
# Function words and the verbs that stand before `at` in a sentence (`look at`, `meet at`): never
# part of a local part, never the first label of a spoken domain.
_STOP_WORDS: Final = frozenset(
    (
        "is was are were be been being am it its it's that that's this these those there there's "
        "here here's what what's who who's my mine your yours our his her hers their me you we "
        "they he she him them us i'm i've i'll i'd you're you've you'll we're we've we'll they're "
        "he's she's let's at to on in of for from with by and or but so then than the an as if "
        "into onto over about please send sent sending write wrote written spell spelled spelt "
        "spelling type typed use used using try call called give gave got get have has had do "
        "does did don't doesn't didn't can can't could would should shall must just also "
        "actually yes yeah yep no nope not okay ok right sure thanks thank sorry hello hi hey um "
        "uh er erm well alright great perfect cool fine bye look looks looked looking see seen "
        "saw meet meeting met stay staying stayed arrive arrived arriving work working worked "
        "aim stare laugh contact reach reached"
    ).split()
)
_NOT_FIRST_LABELS: Final = frozenset({*_STOP_WORDS, "a", "i"})
# A word, then a spelling cue right before a local part: `jsmith, that's j-s-m-i-t-h`.
_SPELL_CUE_RE: Final = re.compile(
    r"(?<!\S)(?P<word>[\w.%+'-]{1,64}),?\s+(?:that'?s|that\s+is|it'?s|it\s+is|spelled|spelt"
    r"|spelling)[,:]?\s+\Z"
)
_SPELL_LOOKBACK: Final = 96
_MARKER_LOOKBACK: Final = 30
_LABEL_CHARS: Final = 63
_SPOKEN_TOKENS: Final = 4
_WRITTEN_TOKENS: Final = 3
_SPOKEN_CHARS: Final = 96
_WRITTEN_CHARS: Final = 64
_KEYWORD_BEFORE: Final = 12
_KEYWORD_AFTER: Final = 4
_MIN_LABELS: Final = 2


def _stop_word(piece: str) -> bool:
    return piece.replace("\u2019", "'") in _STOP_WORDS


def _numeric(piece: str) -> bool:
    return piece.isdigit() or is_number_word(piece) or piece in _NUMERIC


@dataclass
class _Walk:
    """The state of one local-part walk, right to left (mutable, private)."""

    limit: int
    found: int | None = None
    numeric: bool = False  # the piece taken last (to the right) was a digit group or number word
    joined: bool = False  # the piece taken last was a joiner, or the walk starts inside a word

    def take(self, piece: str, start: int) -> bool:
        """Count `piece` in; False if it is one token too many."""
        joiner = piece in _JOINERS
        numeric = _numeric(piece)
        letter = len(piece) == 1 and piece.isalpha()
        if not (joiner or letter or (numeric and self.numeric)):
            self.limit -= 1
        if self.limit < 0:
            return False
        if not joiner:
            self.found = start
        self.numeric, self.joined = numeric, joiner
        return True


@dataclass(frozen=True)
class _Scan:
    """One detection copy with its tokens, mail keywords and the ranges others have claimed."""

    norm: Normalized
    folded: str = field(repr=False)
    starts: list[int] = field(repr=False)
    ends: list[int] = field(repr=False)
    ranks: list[int] = field(repr=False)  # counted tokens up to this one (a claim counts once)
    keywords: list[int] = field(repr=False)  # ranks of the tokens that hold a mail keyword
    blockers: Sequence[Span]
    stops: Sequence[Ranged]  # protected booking spans

    def token_at(self, position: int) -> int:
        return bisect_left(self.starts, position + 1) - 1

    def keyword_near(self, start: int, end: int) -> bool:
        rank = self.ranks[self.token_at(start)]
        first = bisect_left(self.keywords, rank - _KEYWORD_BEFORE)
        return (
            first < len(self.keywords)
            and self.keywords[first] <= self.ranks[self.token_at(end - 1)] + _KEYWORD_AFTER
        )

    def blocked(self, start: int, end: int) -> bool:
        return overlaps(*self.norm.to_raw(start, end), self.blockers)

    def stopped(self, start: int, end: int) -> bool:
        """True if the normalized range `[start, end)` touches a protected booking span."""
        return overlaps(*self.norm.to_raw(start, end), self.stops)

    def lone_calendar(self, piece: str, start: int, end: int) -> bool:
        """A month or weekday name whose protected span is the word alone (`april`)."""
        raw_start, raw_end = self.norm.to_raw(start, end)
        return is_calendar_word(piece) and all(
            raw_start <= stop.start and stop.end <= raw_end
            for stop in self.stops
            if stop.start < raw_end and raw_start < stop.end
        )

    def ends_walk(self, piece: str, start: int, end: int) -> bool:
        """A piece no local part holds: punctuation, a function word, a keyword, a claim."""
        return (
            _LOCAL_RE.fullmatch(piece) is None
            or _stop_word(piece)
            or _KEYWORD_RE.search(piece) is not None
            or self.blocked(start, end)
        )

    def local_start(
        self, boundary: int, *, spoken: bool, strong: bool, glued: bool = False
    ) -> int | None:
        """Where the local part before `boundary` begins, or None if no word stands there.

        A dictated address may have commas after its words (`anna, lee, at`); a written one is
        only glued words, so there a comma ends the local part. The walk stops at a protected
        span and at a booking word, except that behind a `strong` marker a lone month or weekday
        name is crossed right before the marker or a joiner. `glued`: a part of the local part is
        already inside the address that starts at `boundary` (`lee@example.com`).
        """
        walk = _Walk(_SPOKEN_TOKENS if spoken else _WRITTEN_TOKENS, joined=glued)
        chars = _SPOKEN_CHARS if spoken else _WRITTEN_CHARS
        index = bisect_left(self.starts, boundary) - 1
        while index >= 0:
            start, end = self.starts[index], min(self.ends[index], boundary)
            if boundary - start > chars:  # before the slice: a huge token costs nothing here
                break
            piece = self.folded[start:end]
            piece = piece.rstrip(",") if spoken else piece
            if self.ends_walk(piece, start, end):
                break
            booked = self.stopped(start, end) or _booking_word(piece)
            crossed = (
                strong
                and (walk.found is None or walk.joined)
                and self.lone_calendar(piece, start, end)
            )
            if (booked and not crossed) or not walk.take(piece, start):
                break
            index -= 1
        return walk.found if walk.found is None else self.spelled_before(walk.found)

    def spelled_before(self, local: int) -> int:
        """`jsmith, that's j-s-m-i-t-h, at ...`: a local part after a spelling cue takes in the
        word before the cue (the same address said once whole); otherwise `local` is kept."""
        cue = _SPELL_CUE_RE.search(self.folded, max(0, local - _SPELL_LOOKBACK), local)
        if cue is None:
            return local
        start, end = cue.span("word")
        piece = self.folded[start:end]
        if self.ends_walk(piece, start, end) or self.stopped(start, end) or _booking_word(piece):
            return local
        return start


def _booking_word(piece: str) -> bool:
    """A plain calendar or booking word (`march`, `tomorrow`, `appointment`)."""
    return piece.isalpha() and is_booking_word(piece)


def _ranks(
    norm: Normalized, starts: list[int], blockers: Sequence[Span]
) -> tuple[list[int], set[int]]:
    """Counted-token ranks, and the raw starts of the tokens no claimed span covers."""
    raw = [norm.to_raw(start, start)[0] for start in starts]
    counted = set(drop_covered(raw, blockers, keep_start=True))
    free = set(drop_covered(raw, blockers, keep_start=False))
    ranks: list[int] = []
    total = 0
    for position in raw:
        total += position in counted
        ranks.append(total)
    return ranks, free


def _scan(norm: Normalized, blockers: Sequence[Span], stops: Sequence[Ranged]) -> _Scan:
    folded = en_casefold(norm.text)
    tokens = list(_TOKEN_RE.finditer(folded))
    starts = [token.start() for token in tokens]
    ranks, free = _ranks(norm, starts, blockers)
    keywords = [
        ranks[i]
        for i, token in enumerate(tokens)
        if _KEYWORD_RE.search(token.group()) and norm.to_raw(starts[i], starts[i])[0] in free
    ]
    return _Scan(
        norm, folded, starts, [token.end() for token in tokens], ranks, keywords, blockers, stops
    )


def _sentence_break(text: str) -> bool:
    """True if an attached dot in `text` is a full stop: `done.Then`, `done.then`."""
    return any(
        _CAPITALISED_RE.match(found.group("next")) is not None
        or _stop_word(en_casefold(found.group("next")))
        for found in _ATTACHED_DOT_RE.finditer(text)
    )


def _plausible(text: str) -> bool:
    """Whether a domain is believable as an address (see the module docstring)."""
    if not any(char.isspace() for char in text):
        return True
    separators = _SEP_RE.findall(text)
    strict = all(_STRICT_SEP_RE.fullmatch(separator) for separator in separators)
    tld = _tld_word(text[text.rfind(separators[-1]) + len(separators[-1]) :])
    if tld in _TLD_LIKE and (strict or tld not in _WORD_TLDS):
        return True
    return strict and len(separators) >= _MIN_LABELS


def _tld_word(text: str) -> str:
    """The casefolded TLD, its spelled letters joined (`c o m` is `com`)."""
    return "".join(en_casefold(text).split())


def _provider_start(scan: _Scan, start: int) -> int:
    """Where a domain starts that begins with a provider said as two words (`g mail dot com`)."""
    label = _FIRST_LABEL_RE.match(scan.folded, start)
    firsts = _SPLIT_PROVIDERS.get(label.group() if label is not None else "", ())
    before = _SPLIT_PROVIDER_RE.search(scan.folded, max(0, start - _LABEL_CHARS), start)
    return before.start() if before is not None and before.group("first") in firsts else start


def _first_label_stop(scan: _Scan, start: int) -> bool:
    label = _FIRST_LABEL_RE.match(scan.folded, start)
    return label is not None and label.group() in _NOT_FIRST_LABELS


def _candidate(scan: _Scan, start: int, end: int) -> bool:
    """Whether `[start, end)` of the copy is a whole, believable domain."""
    text = scan.norm.text[start:end]
    whole = _DOMAIN_RE.fullmatch(text)
    if whole is None:
        return False
    first, stop = start + whole.start("tld"), start + whole.end("tld")
    word = _tld_word(scan.folded[first:stop])
    spelled = stop - first > len(word)
    if scan.stopped(first, stop) or (
        word not in _TLD_LIKE and (spelled or _stop_word(word) or is_booking_word(word))
    ):
        return False
    return _plausible(text)


def _domain_end(scan: _Scan, start: int, end: int) -> int | None:
    """The end of the longest believable domain in the match `[start, end)`, label by label."""
    if _first_label_stop(scan, start):
        return None
    separators = list(_SEP_RE.finditer(scan.norm.text, start, end))
    ends = [separator.start() for separator in separators[1:]] + [end]
    return next((stop for stop in reversed(ends) if _candidate(scan, start, stop)), None)


def _extended(scan: _Scan, end: int) -> int:
    """The end of the address with `uk` after `co` and a tail such as `, all one word`."""
    last = _LAST_WORD_RE.search(scan.folded, max(0, end - _LABEL_CHARS), end)  # bounded
    if last is not None and last.group() in _UK_SECONDS:
        uk = _UK_RE.match(scan.folded, end)
        end = end if uk is None else uk.end()
    tail = _TAIL_RE.match(scan.folded, end)
    return end if tail is None else tail.end()


def _spoken(scan: _Scan, start: int, end: int) -> tuple[int, int] | None:
    domain_end = _domain_end(scan, start, end)
    if domain_end is None:
        return None
    start = _provider_start(scan, start)
    text = scan.norm.text[start:domain_end]
    marker = _MARKER_RE.search(scan.folded, max(0, start - _MARKER_LOOKBACK), start)
    vouched = (
        marker is not None
        or _GLUED_RE.fullmatch(text) is not None
        or scan.keyword_near(start, domain_end)
    )
    if not vouched or (marker is None and _sentence_break(text)):
        return None
    boundary = start if marker is None else marker.start()
    written = marker is not None and "@" in marker.group()
    local = scan.local_start(boundary, spoken=not written, strong=marker is not None)
    return (boundary if local is None else local), _extended(scan, domain_end)


def _domains(scan: _Scan) -> list[tuple[int, int]]:
    """Every dictated domain with its local part. After a match whose first label is a function
    word the search goes on from its second label (`the dot example dot com`)."""
    found: list[tuple[int, int]] = []
    position = 0
    while (match := _DOMAIN_RE.search(scan.norm.text, position)) is not None:
        result = _spoken(scan, match.start(), match.end())
        if result is not None:
            found.append(result)
        position = match.end()
        if result is None and _first_label_stop(scan, match.start()):
            position = _second_label(scan, match.start(), match.end())
    return found


def _second_label(scan: _Scan, start: int, end: int) -> int:
    """Where the second label of the domain match `[start, end)` begins."""
    separator = _SEP_RE.search(scan.norm.text, start, end)
    return end if separator is None else separator.end()


def _written(scan: _Scan, start: int, end: int) -> tuple[int, int]:
    """A literal `@` address: the glued words before it, and no last word that only follows
    `. ` by chance (`anna@gmail.com. tomorrow`)."""
    tail = _WRITTEN_TAIL_RE.search(scan.norm.text, start, end)
    if tail is not None:
        first, stop = tail.span("tld")
        if scan.stopped(first, stop) or scan.folded[first:stop] not in _TLD_LIKE:
            end = tail.start()
    local = scan.local_start(start, spoken=False, strong=True, glued=True)
    return (start if local is None else local), end


def _providers(scan: _Scan) -> list[tuple[int, int]]:
    """`anna at gmail` (no TLD): a marker before a provider name, with a local part before it."""
    found = []
    for match in _PROVIDER_RE.finditer(scan.folded):
        local = scan.local_start(match.start(), spoken=True, strong=True)
        if local is not None:
            found.append((local, match.end()))
    return found


def _ranges(scan: _Scan) -> list[tuple[int, int]]:
    """Every address range of one copy. A rule whose punctuation is absent is not even tried."""
    text = scan.norm.text
    ranges: list[tuple[int, int]] = []
    if "@" in text:
        ranges += [_written(scan, *match.span()) for match in EMAIL_RE.finditer(text)]
        ranges += [_written(scan, *match.span()) for match in _AT_LABEL_RE.finditer(text)]
    if "." in text or _SPOKEN_WORD_RE.search(scan.folded) is not None:
        ranges += _domains(scan)
    return ranges + _providers(scan)


def _united(spans: list[Span]) -> tuple[Span, ...]:
    """Overlapping spans become one; none is dropped, so no part of an address is left over."""
    merged: list[Span] = []
    for span in sorted(spans):
        if merged and span.start < merged[-1].end:
            last = merged.pop()
            merged.append(Span(last.start, max(last.end, span.end), PiiType.EMAIL, Detector.REGEX))
        else:
            merged.append(span)
    return tuple(merged)


def find_emails(
    norms: tuple[Normalized, Normalized], claimed: Sequence[Span], protected: Sequence[Ranged]
) -> tuple[Span, ...]:
    """E-mail spans (raw offsets) found on both detection copies, united.

    `norms` are the copy with number words as digits and the copy without. `claimed` are raw
    spans another detector has validated (numbers); a local part never grows over them, though a
    written address may overlap one (the pack unites the two later). `protected` are the raw
    booking spans of `voxrelay.pii.lang.en.temporal`; a local part stops at one.
    """
    spans = []
    for norm in norms:
        scan = _scan(norm, claimed, protected)
        for start, end in _ranges(scan):
            raw_start, raw_end = norm.to_raw(start, end)
            spans.append(Span(raw_start, raw_end, PiiType.EMAIL, Detector.REGEX))
    return _united(spans)


def detect_emails(text: str) -> tuple[Span, ...]:
    """Written and spoken e-mail addresses in `text`, with no claimed numbers; united."""
    norm = normalize_numbers(text)
    return find_emails(
        (norm, normalize_numbers(text, words=False)), (), protected_spans(text, norm)
    )
