"""An independent last look at masked text for a dictated e-mail address (pure).

`verify_masked` runs the detectors again, which can only confirm what they already know. This
check does not use them: it looks for the words and signs of an address by their own, narrow
rules, so a detector gap shows up as `mask_incomplete` instead of a leaked address.

An anchor is a mail keyword (`mail`, `e-posta`, `meyil`, `adres` and their suffixes) or a spoken
marker (`at`, `et`, `işareti`, `kuyruklu a`). Within `RESIDUE_TOKENS` tokens of an anchor, in
either direction, any of these is residue: an `@`, a dotted `label.tld` token, or `nokta` followed
by a TLD-like word (`com|net|org|edu|gov|info|io|ai|co|tr`). A placeholder (`[EMAIL]`) is none of
them, so a masked address never fires. It stays narrow on purpose:

- `nokta` plus a TLD needs a label token directly before the `nokta` (not a demonstrative such as
  `bu`) and a mail keyword or a marker directly before that label (`at gmail nokta com`); `net`,
  `co` and `tr`, which are also Turkish words, need a second `nokta` near (`net` after `bu nokta`
  is a sentence: `Şuna dikkat et: bu nokta net.`);
- a run of nine or more digits (digits or number words) whose last group is a bare hour with a
  time suffix and that stands outside every protected span (`0532 212 34 12'den`) is residue too
  (`has_number_residue`): a validated number must never reach the output because its last group
  looks like `12'den`;
- a dotted token that stands in a protected booking span (`voxrelay.pii.lang.tr.temporal`) or whose
  second part is capitalised (`ettim.Sonra`, a full stop without a space) is no address.
"""

import re
from bisect import bisect_left, bisect_right
from typing import Final

from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.lang.tr.temporal import protected_in, protected_ranges
from voxrelay.pii.model import overlaps
from voxrelay.pii.text import tr_casefold

RESIDUE_TOKENS: Final = 8
_KEYWORD_RE: Final = re.compile(r"(?<![^\W\d_])(?<!\[)(?:mail|e-?posta|meyil|adres)")
_MARKERS: Final = frozenset({"at", "et", "işareti"})
_TLD_LIKE: Final = frozenset({"com", "net", "org", "edu", "gov", "info", "io", "ai", "co", "tr"})
_DOTTED_RE: Final = re.compile(r"(?<![\w-])[\w-]{1,63}\.[^\W\d_]{2,}")
_TOKEN_RE: Final = re.compile(r"\S+")
_EDGE: Final = ".,;:!?…\"'()"
_WORD_TLDS: Final = frozenset({"net", "co", "tr"})
_NOT_LABELS: Final = frozenset("bu şu o en tek ana her bir".split())
_SENTENCE_DOT_RE: Final = re.compile(r"\.[A-ZÇĞİÖŞÜ][a-zçğıöşüâîû]")
_SECOND_NOKTA_REACH: Final = 6
_GROUP_RE: Final = re.compile(r"[0-9]+")
_GROUP_GAP_RE: Final = re.compile(r"[\s\-./()]{1,2}|,\s?")
_SUFFIX_AFTER_RE: Final = re.compile(
    r"(?:['\u2019](?:[dt][ae]n?|[yn]?[ae])|(?:[dt][ae]n?|[yn]?[ae]))(?![^\W\d_])"
)
_RUN_DIGITS: Final = 9


def _words(text: str) -> list[str]:
    return [match.group().strip(_EDGE) for match in _TOKEN_RE.finditer(tr_casefold(text))]


def _is_anchor(words: list[str], index: int) -> bool:
    word = words[index]
    if word in _MARKERS:
        return True
    if word == "kuyruklu" and index + 1 < len(words) and words[index + 1] == "a":
        return True
    return _KEYWORD_RE.search(word) is not None


def _marks_label(words: list[str], index: int) -> bool:
    """True if `words[index]`, right before a label, is a mail keyword or a marker."""
    word = words[index]
    if word in _MARKERS or _KEYWORD_RE.search(word) is not None:
        return True
    return word == "a" and index > 0 and words[index - 1] == "kuyruklu"


def _second_nokta(words: list[str], index: int) -> bool:
    """Another `nokta` near the one at `index` (a domain with two labels)."""
    near = words[max(0, index - _SECOND_NOKTA_REACH) : index + _SECOND_NOKTA_REACH + 1]
    return near.count("nokta") > 1


def _nokta_evidence(words: list[str], index: int) -> bool:
    """`label nokta tld` with a keyword or a marker right before the label."""
    if words[index] != "nokta" or index < 2 or index + 1 >= len(words):  # noqa: PLR2004
        return False
    tld = words[index + 1]
    if (
        tld not in _TLD_LIKE
        or words[index - 1] in _NOT_LABELS
        or not _marks_label(words, index - 2)
    ):
        return False
    return tld not in _WORD_TLDS or _second_nokta(words, index)


def _is_evidence(words: list[str], raw: list[str], original: list[str], index: int) -> bool:
    """`@`, a `label.tld` token, or `label nokta tld` (see the module docstring)."""
    token = raw[index]
    if "@" in token:
        return True
    if _DOTTED_RE.search(token) is not None:
        return _SENTENCE_DOT_RE.search(original[index]) is None
    return _nokta_evidence(words, index)


def has_email_residue(masked_text: str) -> bool:
    """True if `masked_text` still carries the signs of a dictated or written e-mail address."""
    folded = tr_casefold(masked_text)
    tokens = list(_TOKEN_RE.finditer(folded))
    raw = [match.group() for match in tokens]
    words = _words(masked_text)
    anchors = [i for i in range(len(words)) if _is_anchor(words, i)]
    if not anchors:
        return False
    original = [match.group() for match in _TOKEN_RE.finditer(masked_text)]
    booked = protected_in(masked_text)
    evidence = [
        i
        for i in range(len(raw))
        if not overlaps(tokens[i].start(), tokens[i].end(), booked)
        and _is_evidence(words, raw, original, i)
    ]
    return any(
        bisect_right(evidence, anchor + RESIDUE_TOKENS)
        > bisect_left(evidence, max(0, anchor - RESIDUE_TOKENS))
        for anchor in anchors
    )


def has_number_residue(masked_text: str) -> bool:
    """True if nine or more digits in one run end in a bare suffixed hour (`... 34 12'den`)."""
    norm = normalize_numbers(masked_text)
    text = tr_casefold(norm.text)
    booked = protected_ranges(norm)
    groups = [
        match
        for match in _GROUP_RE.finditer(text)
        if not overlaps(match.start(), match.end(), booked)
    ]
    runs: list[list[re.Match[str]]] = []
    for group in groups:
        if runs and _GROUP_GAP_RE.fullmatch(text, runs[-1][-1].end(), group.start()):
            runs[-1].append(group)
        else:
            runs.append([group])
    return any(
        sum(len(group.group()) for group in run) >= _RUN_DIGITS
        and _SUFFIX_AFTER_RE.match(text, run[-1].end()) is not None
        for run in runs
    )
