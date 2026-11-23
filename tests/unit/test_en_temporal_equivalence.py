"""English pack: the linear booking-span lookup gives exactly the spans of the quadratic original.

`_reference_ranges` below is the earlier implementation of `protected_ranges` (a scan of every
known span per lookup, a backtracking joining-gap regex), kept only here. The module's own
patterns are shared, so the comparison isolates the lookup and the joining. Inputs: generated
token soups of booking words, digit groups and separators, the fictional calls of
`tests.pii_gen_en`, and every string literal of the English unit tests.
"""

import ast
import re
from pathlib import Path
from typing import Final

from hypothesis import given, settings
from hypothesis import strategies as st

from tests import pii_gen_en
from tests.support import REPO_ROOT
from voxrelay.pii.lang.en import temporal
from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.model import Region
from voxrelay.pii.text import en_casefold

_OLD_JOINING_GAP: Final = re.compile(
    r"\s*(?:,|[-\u2013]|(?:and|or|to|at|on|from|till|until|through|by|around)\s)?\s*"
)
Spans = list[tuple[int, int]]
MAX_LITERAL: Final = 5_000  # longer literals are generated texts, not phrases
MIN_LITERALS: Final = 1_000


def _old_inside(position: int, ranges: Spans) -> bool:
    return any(start <= position < end for start, end in ranges)


def _old_group_before(text: str, start: int, known: Spans) -> bool:
    before = text[max(0, start - temporal._BEFORE_WINDOW) : start]
    behind = temporal._DIGIT_BEFORE.search(before)
    return behind is not None and not _old_inside(start - len(before) + behind.start(), known)


def _old_group_after(text: str, end: int, known: Spans) -> bool:
    ahead = temporal._DIGIT_AFTER.match(text, end)
    return ahead is not None and not _old_inside(ahead.end() - 1, known)


def _old_clear(folded: str, span: tuple[int, int], known: Spans) -> bool:
    start, end = span
    bare = folded[start].isdigit() and temporal._WRITTEN_CLOCK.match(folded, start) is None
    if bare and _old_group_before(folded, start, known):
        return False
    return not (folded[end - 1].isdigit() and _old_group_after(folded, end, known))


def _old_address_after(cased: str, end: int, known: Spans) -> bool:
    word = temporal._WORD_AFTER.match(cased, end)
    if word is None or not word.group(1).isupper() or _old_inside(word.start(1), known):
        return False
    return not (word.group(1) == "I" and not word.group(2))


def _old_merged(folded: str, ranges: Spans) -> Spans:
    merged: Spans = []
    for start, end in ranges:
        if merged and (
            start <= merged[-1][1] or _OLD_JOINING_GAP.fullmatch(folded, merged[-1][1], start)
        ):
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _old_ranges(folded: str, cased: str) -> Spans:
    spans = [m.span() for pattern in temporal._PATTERNS for m in pattern.finditer(folded)]
    at_rule = [m.span() for m in temporal._AT_RULE.finditer(folded)]
    seen = sorted([*spans, *at_rule])
    candidates = sorted(
        [*spans, *(s for s in at_rule if not _old_address_after(cased, s[1], seen))]
    )
    known = _old_merged(folded, candidates)
    dates = [
        m.span()
        for pattern in temporal._NUMERIC_DATES
        for m in pattern.finditer(folded)
        if not temporal.keyword_before(folded, m.start())
    ]
    durations = [m.span() for p in temporal._ISOLATED_PATTERNS for m in p.finditer(folded)]
    numeric = [
        (start, end)
        for start, end in [*dates, *durations]
        if not _old_group_before(folded, start, known) and not _old_group_after(folded, end, known)
    ]
    known = sorted([*candidates, *numeric])
    kept = [span for span in candidates if _old_clear(folded, span, known)]
    return sorted([*kept, *numeric])


def _reference_ranges(text: str) -> tuple[Region, ...]:
    normalized = normalize_numbers(text)
    folded = en_casefold(normalized.text)
    ranges = _old_merged(folded, _old_ranges(folded, normalized.text))
    return tuple(Region(start, end) for start, end in ranges)


def _same(text: str) -> None:
    assert temporal.protected_ranges(normalize_numbers(text)) == _reference_ranges(text), text


def _literals() -> list[str]:
    found: list[str] = []
    for path in sorted(Path(REPO_ROOT / "tests" / "unit").glob("test_en_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                found.append(node.value)
    return [text for text in found if len(text) < MAX_LITERAL]


_TOKENS: Final = (
    *("at", "by", "from", "to", "and", "or", "on", "the", "of", "in", "next", "this", "half"),
    *("past", "quarter", "between", "sort code", "card", "phone", "number", "is", "no.", "May"),
    *("March", "Tuesday", "tomorrow", "noon", "pm", "a.m.", "o'clock", "morning", "5th"),
    *("fifth", "days", "weeks", "minutes", "Main", "Street", "Baker", "I", "I'm", "oh"),
    *("four", "thirty", "two", "twenty", "seven", "double", "4", "12", "22", "2027", "555"),
    *("4:30", "5/3", "5/3/2027", "20-01-15", "03.05.27", "0", "07700", "x"),
)
_SEPS: Final = (" ", "  ", ", ", "-", " - ", ".", "/", ": ", "\t", " , ", "  ,  ", "\n")


@st.composite
def _soup(draw: st.DrawFn) -> str:
    tokens = draw(st.lists(st.sampled_from(_TOKENS), max_size=24))
    parts = [part for token in tokens for part in (token, draw(st.sampled_from(_SEPS)))]
    return "".join(parts)


@settings(max_examples=1_500)
@given(_soup())
def test_token_soups_give_the_original_spans(text: str) -> None:
    _same(text)


@settings(max_examples=300)
@given(pii_gen_en.english_call())
def test_generated_calls_give_the_original_spans(call: pii_gen_en.EnglishCall) -> None:
    _same(call.text)


def test_every_english_test_literal_gives_the_original_spans() -> None:
    literals = _literals()
    assert len(literals) > MIN_LITERALS  # the corpus is really read
    for text in literals:
        _same(text)


def test_long_adversarial_repeats_give_the_original_spans() -> None:
    for unit in (
        "at 4 Main Street at four pm ",
        "5551234567 booking at 4 12 34 56 7 pm ",
        "1111 1111 11 pm ",
    ):
        _same(unit * 200)
    _same("at 4" + " " * 300 + "x at 5")
