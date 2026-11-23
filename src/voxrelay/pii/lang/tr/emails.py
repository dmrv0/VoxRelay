"""Written, spoken and partial e-mail addresses in text (pure).

Detectors, all on the detection copy of the text (see `voxrelay.pii.lang.tr.numbers`), every range
mapped back to raw offsets:

- the written form `EMAIL_RE` (a literal `@`); the words glued before it are part of the local
  part, so `ahmet kaya@x.com` is masked whole (it fails safe);
- one domain-anchored rule for everything dictated: a domain `LABEL (SEP LABEL)* SEP TLD`, where
  SEP is a dot (spaces allowed on one side) or the spoken `nokta` (commas allowed around it), and
  the TLD is any 2 to 6 letters. A domain only counts when something else says it belongs to an
  address: a marker right before it (`@`, `et`, `at`, `et işareti`, `kuyruklu a`), a mail keyword
  within a few tokens, or a whitespace-free token of three or more dotted parts (`85.gmail.com`);
- a domain whose separators are not plain attached dots (`gmail nokta com`, `gelmedi. tamam`)
  must also end in a TLD-like word (`com|net|org|edu|gov|info|io|ai|co|tr`) or have two labels,
  so `en önemli nokta bu` is not an address even next to `adres`;
- without a TLD: a literal `@` between two words (`dmrv0 @ gmail`), or a spoken marker with a
  mail keyword in reach and a local part before it (`mail adresim dmrv0 at gmail`).

Once a domain counts, the local part is whatever up to four tokens of words, digits and
trailing-comma words stand before the marker or the domain, stopping at sentence punctuation, a
placeholder, a mail keyword or a number another detector already claimed. Joiners (`nokta`,
`tire`, `alt çizgi`) and single spelled letters do not count as tokens; the whole local part is at
most 64 characters. Tokens in the keyword windows are counted with a claimed number as one token.

It runs twice, on the copy with number words as digits (`seksen beş` is one token, `85`) and on
the copy without (a TLD like `on` must stay letters), and the ranges are united.

Booking dates and times are not part of any address (`voxrelay.pii.lang.tr.temporal`): the
local-part walk stops at a protected span and at a plain calendar or booking word, and after a dot
followed by a space a protected or booking word, a sentence word, an upper-case word (`lütfen. TC`)
or a word with a non-ASCII letter is not a TLD (`gmail nokta com. yarın 14:00`). The fuzzy marker
rule needs a strong marker (`@`, `at`, `et işareti`, `kuyruklu a`); the bare verb `et` counts only
when its label is followed by `nokta` or a dot (`... et gmail nokta`), and a label or a local part
of verbs and function words (`teyit et lütfen`, `yok at bakalım`) is no address. A `nokta` domain
whose first label is a demonstrative (`bu nokta net`) is none either. An attached dot before a
capitalised word or a sentence word (`ettim.Sonra`) is a sentence break unless a marker precedes. A
literal `@` address ignores all of this except the TLD rule.
"""

import re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from voxrelay.pii.lang.tr.names import NOT_NAMES
from voxrelay.pii.lang.tr.temporal import is_booking_word, is_calendar_word, protected_spans
from voxrelay.pii.model import Detector, PiiType, Ranged, Span, drop_covered, overlaps
from voxrelay.pii.normalize import Normalized
from voxrelay.pii.text import tr_casefold
from voxrelay.pii.validators import EMAIL_RE

_LABEL = r"[^\W_][\w-]{0,62}"
# A dot followed by a capitalised word is the next sentence, not a domain (`gmail.com. Tamam`).
_NEXT_SENTENCE = r"(?-i:(?![A-ZÇĞİÖŞÜ][a-zçğıöşüâîû]))"
_SEP = rf"(?:\.|(?:\s+\.\s*|\.\s+){_NEXT_SENTENCE}|,?\s+(?i:nokta),?\s+)"
_DOMAIN_RE: Final = re.compile(
    rf"(?<![\w-]){_LABEL}(?:{_SEP}{_LABEL}){{0,7}}{_SEP}[^\W\d_]{{2,6}}(?!\w)"
)
_TLDS = "com|net|org|edu|gov|info|io|ai|co|tr"
_TLD_LIKE: Final = frozenset(_TLDS.split("|"))
# The one narrow fallback: with an explicit marker right before it, `x et gmail com` (spaces only)
# counts when the last word is a common TLD. The main rule above stays free of any list.
_BARE_RE: Final = re.compile(
    rf"(?<![\w-]){_LABEL},?\s+(?:com\s+tr|com|net|org|edu|gov|info|biz|io|ai|co|tr)(?!\w)"
)
_GLUED_RE: Final = re.compile(r"[\w-]+(?:\.[\w-]+){2,}")
_STRONG = r"(?:at(?:,?\s+işareti)?|et,?\s+işareti|kuyruklu\s+a)"
_MARKER = rf"(?:{_STRONG}|et)"
_MARKER_RE: Final = re.compile(rf"(?:(?<!\S){_MARKER},?\s+|@\s*)\Z")
# The bare verb `et` is the one weak marker: it is also what `not et lütfen` says.
_BARE_ET_RE: Final = re.compile(r"et,?")
_NOKTA_OR_DOT_RE: Final = re.compile(r"\s*(?:nokta|\.)")
# A marker with a label after it but no TLD: only with a mail keyword near (see `_bare_labels`).
_MARKER_WORD_RE: Final = re.compile(r"(?<!\S)(?:et|at|kuyruklu)(?![^\W\d_])")
_MARKED_LABEL_RE: Final = re.compile(
    rf"(?<!\S)(?P<marker>{_MARKER}),?\s+(?=[\w-]*[^\W\d_])(?P<label>{_LABEL})"
)
_AT_LABEL_RE: Final = re.compile(
    rf"(?<![@\w.%+-])[\w.%+-]{{1,64}}\s?@\s?(?=[\w-]*[^\W\d_]){_LABEL}"
)
_KEYWORD_RE: Final = re.compile(r"(?<![^\W\d_])(?<!\[)(?:mail|e-?posta|meyil|adres)")
_LOCAL_RE: Final = re.compile(r"[\w.%+-]*[\w%+-]")
_TOKEN_RE: Final = re.compile(r"\S+")
_LETTERS_RE: Final = re.compile(r"[^\W\d_]+")
_DAY_RE: Final = re.compile(r"\d{1,2}\.?")
_YEAR_RE: Final = re.compile(r"(?:19|20)\d\d")
_NOKTA_RE: Final = re.compile(r"(?i:nokta)")
_SEPARATORS_RE: Final = re.compile(r"(?i:nokta)|\.")
_JOINERS: Final = frozenset({"nokta", "tire", "alt", "çizgi"})
_NOT_LABELS: Final = frozenset({*NOT_NAMES, "saat", "sabah", "akşam", "öğle"})
# Verbs and function words that follow `at`/`et` in a sentence (`teyit et lütfen`): never a label,
# and a local part made only of them is not an address.
_NOT_WORDS: Final = frozenset(
    (
        "teyit not iptal kontrol yok bakalım bakın bak teslim lütfen tamam tamamdır evet peki "
        "sonra hayır tmm olur değil var bana size sizi bizi şimdi gönder gönderin yaz yazın yazdım "
        "söyle söyleyin al alın ver verin ettim ederim ederiz edin ama ve ile için"
    ).split()
)
# Demonstratives and quantifiers: the first label of a `nokta` domain is never one of them.
_NOT_FIRST_LABELS: Final = frozenset("bu şu o en tek ana her bir".split())
_TAIL_RE: Final = re.compile(r"(?:\.\s+|\s+\.\s+)(?P<tld>[^\W\d_]+)\Z")
_ATTACHED_DOT_RE: Final = re.compile(r"\.(?P<next>[^\W\d_][\w-]*)")
_CAPITALISED_RE: Final = re.compile(r"[A-ZÇĞİÖŞÜ][a-zçğıöşüâîû]")
_PLAIN_WORD_RE: Final = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?")
_MARKER_LOOKBACK: Final = 30
_LOCAL_TOKENS: Final = 4
_LOCAL_CHARS: Final = 64
_KEYWORD_BEFORE: Final = 12
_KEYWORD_AFTER: Final = 4
_MIN_LABELS: Final = 2


@dataclass(frozen=True)
class _Scan:
    """One detection copy with its tokens, mail keywords and the ranges others have claimed."""

    norm: Normalized
    folded: str
    starts: list[int]
    ends: list[int]
    ranks: list[int]  # counted tokens up to and including this one (a claimed span counts once)
    keywords: list[int]  # ranks of the tokens that hold a mail keyword outside claimed spans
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
        raw_start, raw_end = self.norm.to_raw(start, end)
        return any(span.start < raw_end and raw_start < span.end for span in self.blockers)

    def stopped(self, start: int, end: int) -> bool:
        """True if the normalized range `[start, end)` touches a protected booking span."""
        return overlaps(*self.norm.to_raw(start, end), self.stops)

    def _crosses(self, index: int, piece: str, taken: bool, day_open: bool) -> tuple[bool, bool]:
        """Whether a strong marker's walk goes on through a calendar token, and the new `day_open`.

        A month or weekday name alone can be a name (`nisan at gmail`), so it is crossed, unless a
        day number stands before it and a word has been taken already (`5 Kasım ali at`: a date).
        A date right next to the marker (`ali 5 kasım at`) is crossed whole, and so is a year
        right after a calendar word (`nisan 1990`).
        """
        before = self.folded[self.starts[index - 1] : self.ends[index - 1]] if index else ""
        if is_calendar_word(piece):
            dated = _DAY_RE.fullmatch(before) is not None
            return not (dated and taken), dated
        if day_open and _DAY_RE.fullmatch(piece) is not None:
            return True, False
        return _YEAR_RE.fullmatch(piece) is not None and is_calendar_word(before), False

    def local_start(
        self,
        boundary: int,
        limit: int,
        *,
        spoken: bool = False,
        strong: bool = False,
        glued: bool = False,
    ) -> int | None:
        """Where the local part before `boundary` begins (at most `limit` counted tokens).

        A dictated address may have commas after its words (`ahmet, kaya, at`); a written one is
        only glued words, so there a comma ends the local part. The walk stops at a protected span
        and at a booking word, except behind a `strong` marker, where calendar names are crossed
        (`_crosses`). `glued`: a part of the local part is already inside the address that starts at
        `boundary` (`ali@gmail.com`).
        """
        found: int | None = None
        day_open = False
        index = bisect_left(self.starts, boundary) - 1
        while index >= 0:
            start, end = self.starts[index], min(self.ends[index], boundary)
            piece = self.folded[start:end]
            piece = piece.rstrip(",") if spoken else piece
            if (
                _LOCAL_RE.fullmatch(piece) is None
                or _KEYWORD_RE.search(piece) is not None
                or self.blocked(start, end)
                or boundary - start > _LOCAL_CHARS
            ):
                break
            if self.stopped(start, end) or _booking_word(piece):
                crossed, day_open = (
                    self._crosses(index, piece, glued or found is not None, day_open)
                    if strong
                    else (False, False)
                )
                if not crossed:
                    break
            else:
                day_open = False
            joiner = piece in _JOINERS
            if not joiner and (len(piece) > 1 or not piece.isalpha()):
                limit -= 1
            if limit < 0:
                break
            if not joiner:
                found = start
            index -= 1
        return found


def _booking_word(piece: str) -> bool:
    """A plain calendar or booking word (`kasım`, `randevumu`); `randevu.ali` is not one."""
    return _PLAIN_WORD_RE.fullmatch(piece) is not None and is_booking_word(piece)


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
    return ranks, {position for position in raw if position in free}


def _scan(norm: Normalized, blockers: Sequence[Span], stops: Sequence[Ranged]) -> _Scan:
    folded = tr_casefold(norm.text)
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


def _trim_tld(scan: _Scan, start: int, end: int) -> int:
    """The end of the address `[start, end)` without a last word that only follows `. ` by chance.

    After a dot and a space the last word is a TLD only if it is plain ASCII and neither a
    booking word, a protected span nor a sentence word (`com. yarın 14:00`, `gmail.com. saat 14`,
    `com. sonra`, `com. teşekkürler`).
    """
    tail = _TAIL_RE.search(scan.norm.text, start, end)
    if tail is None:
        return end
    first, last = tail.span("tld")
    word = scan.folded[first:last]
    plain = (
        word.isascii()
        and not scan.norm.text[first:last].isupper()
        and word not in _NOT_WORDS
        and not is_booking_word(word)
    )
    return end if plain and not scan.stopped(first, last) else tail.start()


def _written(match: re.Match[str], scan: _Scan) -> tuple[int, int]:
    start = scan.local_start(match.start(), _LOCAL_TOKENS - 1, strong=True, glued=True)
    end = _trim_tld(scan, match.start(), match.end())
    return (match.start() if start is None else start), end


def _attached(text: str) -> bool:
    """True if the domain is plain dots with no spaces: `gmail.com`, not `gmail nokta com`."""
    return not any(char.isspace() for char in text)


def _sentence_break(text: str) -> bool:
    """True if an attached dot in `text` is a full stop: `ettim.Sonra`, `yazdım.tamam`."""
    return any(
        _CAPITALISED_RE.match(found.group("next")) is not None
        or tr_casefold(found.group("next")) in _NOT_LABELS | _NOT_WORDS
        for found in _ATTACHED_DOT_RE.finditer(text)
    )


def _plausible(text: str, *, marked: bool) -> bool:
    """Whether a domain with spoken or spaced separators is believable as an address.

    `nokta` always needs a TLD-like last word or two labels; a spaced dot only does when no marker
    stands before it (`gelmedi. tamam` after `mail` is a sentence, `x at y . z` is an address). A
    `nokta` domain never starts with a demonstrative (`bu nokta net`), and a first label that is a
    verb or a function word (`lütfen. Tamam`) is no domain.
    """
    if _attached(text) or (marked and _NOKTA_RE.search(text) is None):
        return True
    letters = list(_LETTERS_RE.finditer(text))
    last = letters[-1]
    separators = _SEPARATORS_RE.findall(text[: last.start()])
    word = last.group().casefold()
    first = tr_casefold(letters[0].group())
    if first in _NOT_WORDS or ("." not in text and first in _NOT_FIRST_LABELS):
        return False
    return word in _TLD_LIKE or len(separators) >= _MIN_LABELS


def _spoken(
    match: re.Match[str], scan: _Scan, *, marker_only: bool = False
) -> tuple[int, int] | None:
    domain_start, domain_end = match.span()
    domain_end = _trim_tld(scan, domain_start, domain_end)
    text = scan.norm.text[domain_start:domain_end]
    if domain_end != match.end() and _DOMAIN_RE.fullmatch(text) is None:
        return None
    marker = _MARKER_RE.search(scan.folded, max(0, domain_start - _MARKER_LOOKBACK), domain_start)
    glued = _GLUED_RE.fullmatch(text) is not None
    vouched = marker is not None or (
        not marker_only and (glued or scan.keyword_near(domain_start, domain_end))
    )
    if (
        not vouched
        or not _plausible(text, marked=marker is not None)
        or (marker is None and _sentence_break(text))
    ):
        return None
    boundary = domain_start if marker is None else marker.start()
    written = marker is not None and marker.group().lstrip().startswith("@")
    strong = marker is not None and _BARE_ET_RE.fullmatch(marker.group().strip()) is None
    start = scan.local_start(boundary, _LOCAL_TOKENS, spoken=not written, strong=strong)
    return (boundary if start is None else start), domain_end


def _only_function_words(words: str) -> bool:
    return all(word.strip(",") in _NOT_WORDS for word in words.split())


def _bare_labels(scan: _Scan) -> list[tuple[int, int]]:
    """`dmrv0 at gmail` and `dmrv0 @ gmail`: no TLD, but a marker that says what this is."""
    found = []
    if "@" in scan.folded:
        found = [_written(match, scan) for match in _AT_LABEL_RE.finditer(scan.norm.text)]
    for match in _MARKED_LABEL_RE.finditer(scan.folded):
        label = match.group("label")
        weak = _BARE_ET_RE.fullmatch(match.group("marker")) is not None
        start = scan.local_start(match.start(), _LOCAL_TOKENS, spoken=True, strong=not weak)
        if (
            start is not None
            and label not in _NOT_LABELS | _NOT_WORDS
            and not (weak and _NOKTA_OR_DOT_RE.match(scan.folded, match.end()) is None)
            and not _only_function_words(scan.folded[start : match.start()])
            and scan.keyword_near(match.start(), match.end())
        ):
            found.append((start, match.end()))
    return found


def _ranges(scan: _Scan) -> list[tuple[int, int]]:
    """Every address range of one copy. A rule whose punctuation is absent is not even tried."""
    text = scan.norm.text
    ranges: list[tuple[int, int]] = []
    if "@" in text:
        ranges = [_written(match, scan) for match in EMAIL_RE.finditer(text)]
    found: list[tuple[int, int] | None] = []
    if "." in text or "nokta" in scan.folded:
        found += [_spoken(match, scan) for match in _DOMAIN_RE.finditer(text)]
    if "@" in text or _MARKER_WORD_RE.search(scan.folded) is not None:
        found += [_spoken(match, scan, marker_only=True) for match in _BARE_RE.finditer(text)]
    return ranges + _bare_labels(scan) + [item for item in found if item is not None]


def _united(spans: list[Span]) -> tuple[Span, ...]:
    """Overlapping spans become one; none is dropped, so no part of an address is left over."""
    merged: list[Span] = []
    for span in sorted(spans):
        if merged and span.start < merged[-1].end:
            last = merged.pop()
            end = max(last.end, span.end)
            merged.append(Span(last.start, end, PiiType.EMAIL, Detector.REGEX))
        else:
            merged.append(span)
    return tuple(merged)


def find_emails(
    copies: Sequence[Normalized],
    blockers: Sequence[Span],
    protected: Sequence[Ranged] | None = None,
) -> tuple[Span, ...]:
    """E-mail spans (raw offsets) found on each detection copy, united.

    `blockers` are raw spans another detector has claimed (validated numbers); a local part never
    grows over them. `protected` are the booking spans of `voxrelay.pii.lang.tr.temporal` (computed
    from the first copy if None); a local part stops at one.
    """
    stops = protected_spans(copies[0].raw, copies[0]) if protected is None else protected
    spans = []
    for norm in copies:
        scan = _scan(norm, blockers, stops)
        for start, end in _ranges(scan):
            raw_start, raw_end = norm.to_raw(start, end)
            spans.append(Span(raw_start, raw_end, PiiType.EMAIL, Detector.REGEX))
    return _united(spans)
