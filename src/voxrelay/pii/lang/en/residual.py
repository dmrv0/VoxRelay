"""An independent last look at masked English text for an e-mail address or a number (pure).

`verify_masked` runs the detectors again, which can only confirm what they already know. These
checks do not use them: they look for the words and signs of an address by their own, narrow
rules, so a detector gap shows up as `mask_incomplete` instead of a leaked address.

An anchor is a mail keyword (`email`, `e-mail`, `mail`, `address`, a provider name such as `gmail`,
and their plurals and verb forms) or the marker `at`. Within `RESIDUE_TOKENS` tokens of an anchor,
in either direction, any of these is residue: an `@`, a dotted `label.tld` token, or `dot`
followed by `com|net|org|edu|gov|io` or `co (dot) uk`. A placeholder (`[EMAIL]`) is none of them,
so a masked address never fires. It stays narrow on purpose, because `at` is everywhere:

- `dot` plus a TLD needs a label token directly before the `dot`, and a function word (`the dot
  com bubble`, `a dot com startup`), a keyword or a placeholder is no label;
- a dotted token that stands in a protected booking span (`voxrelay.pii.lang.en.temporal`) or
  whose second part is capitalised or a function word (`done.Then`, `done.then`, a full stop
  without a space) is no address; `4.30`, `p.m.` and `e.g.` have no two letters after a dot.

`has_number_residue` is the English twin of the Turkish suffix rule: a run of nine or more digits
(digits or number words) whose last group is a bare clock hour (`1` to `12`, `07`) with `am`,
`pm` or `o'clock` right after it and that stands outside every protected span (`... 0147 7 pm`).
English puts the time word after the number instead of a suffix on it; the booking rules refuse
to protect such an hour when a digit group stands right before it, so a validated number must
never reach the output because its last group looks like `7 pm`. A last group that is no hour
(`789 pm`, `13 pm`) no booking rule can claim, so the detectors saw the whole run: no residue.
A run that a protected time follows across a word (`0147, at 7 pm`) is a number next to a time,
which the detectors handle; it is not residue.
"""

import re
from bisect import bisect_left, bisect_right
from typing import Final

from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.temporal import protected_in, protected_ranges
from voxrelay.pii.model import overlaps
from voxrelay.pii.text import en_casefold

RESIDUE_TOKENS: Final = 8
_KEYWORD_RE: Final = re.compile(
    r"(?<![^\W\d_])(?<!\[)(?:e-?mail|mail|address|gmail|googlemail|outlook|hotmail|yahoo"
    r"|icloud|aol|protonmail|msn|live)(?:e?s|ed|ing)?(?![^\W\d_])"
)
# A provider name is a fine label (`at gmail dot com`); the generic words are not (`email dot com`).
_GENERIC_RE: Final = re.compile(r"(?<![^\W\d_])(?:e-?mail|mail|address)(?:e?s|ed|ing)?(?![^\W\d_])")
_MARKER: Final = "at"
_TLDS: Final = frozenset({"com", "net", "org", "edu", "gov", "io"})
_DOTTED_RE: Final = re.compile(r"(?<![\w-])[\w-]{1,63}\.(?P<next>[^\W\d_]{2,})")
_LABEL_RE: Final = re.compile(r"[\w-]+")
_TOKEN_RE: Final = re.compile(r"\S+")
_EDGE: Final = ".,;:!?…\"'()"
_CAPITALISED_RE: Final = re.compile(r"[A-Z][a-z]")
_NOT_LABELS: Final = frozenset(
    (
        "a an the this that these those it its my your our their his her me you we they he she "
        "us i to of on in at for from with by and or but so then than as is was are be dot "
        "period point"
    ).split()
)
_SENTENCE_WORDS: Final = frozenset(
    "then so and but we i the it you ok okay thanks bye yes no sorry please now".split()
)
_GROUP_RE: Final = re.compile(r"[0-9]+")
_GROUP_GAP_RE: Final = re.compile(r"[\s\-./()]{1,2}|,\s?")
_TIME_AFTER_RE: Final = re.compile(r"\s?(?:[ap]\.?m\.?|o['\u2019]?\s?clock)(?![^\W\d_])")
_CLOCK_HOUR_RE: Final = re.compile(r"0?[1-9]|1[0-2]")
_RUN_DIGITS: Final = 9


def _words(folded: str) -> list[str]:
    return [match.group().strip(_EDGE) for match in _TOKEN_RE.finditer(folded)]


def _is_anchor(word: str) -> bool:
    return word == _MARKER or _KEYWORD_RE.search(word) is not None


def _is_label(word: str) -> bool:
    return (
        _LABEL_RE.fullmatch(word) is not None
        and word not in _NOT_LABELS
        and _GENERIC_RE.search(word) is None
    )


def _dot_evidence(words: list[str], index: int) -> bool:
    """`label dot tld` (or `label dot co (dot) uk`) at `index`, the `dot`."""
    if words[index] != "dot" or index == 0 or index + 1 >= len(words):
        return False
    if not _is_label(words[index - 1]):
        return False
    tld = words[index + 1]
    if tld in _TLDS:
        return True
    after = words[index + 2 : index + 4]
    return tld == "co" and (after[:1] == ["uk"] or after == ["dot", "uk"])


def _sentence_word(following: str) -> bool:
    """The word after an attached dot starts the next sentence: `Then`, `then`."""
    return _CAPITALISED_RE.match(following) is not None or en_casefold(following) in _SENTENCE_WORDS


def _is_evidence(words: list[str], raw: list[str], original: list[str], index: int) -> bool:
    """`@`, a `label.tld` token, or `label dot tld` (see the module docstring)."""
    token = raw[index]
    if "@" in token:
        return True
    dotted = _DOTTED_RE.search(token)
    if dotted is not None:  # the casefold keeps lengths, so the offsets hold in `original`
        return not _sentence_word(original[index][dotted.start("next") : dotted.end("next")])
    return _dot_evidence(words, index)


def has_email_residue(masked_text: str) -> bool:
    """True if `masked_text` still carries the signs of a dictated or written e-mail address."""
    folded = en_casefold(masked_text)
    tokens = list(_TOKEN_RE.finditer(folded))
    words = _words(folded)
    anchors = [i for i, word in enumerate(words) if _is_anchor(word)]
    if not anchors:
        return False
    raw = [match.group() for match in tokens]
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
    """True if nine or more digits in one run end in a bare clock hour (`... 0147 7 pm`)."""
    norm = normalize_numbers(masked_text)
    text = en_casefold(norm.text)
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
        sum(len(group.group()) for group in run) >= _RUN_DIGITS and _ends_in_hour(text, run[-1])
        for run in runs
    )


def _ends_in_hour(text: str, last: re.Match[str]) -> bool:
    """`last` is a clock hour (`1`..`12`, `07`) with `am`, `pm` or `o'clock` right after it."""
    return (
        _CLOCK_HOUR_RE.fullmatch(last.group()) is not None
        and _TIME_AFTER_RE.match(text, last.end()) is not None
    )
