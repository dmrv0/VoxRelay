"""English names through the masking engine: leaks, protections and properties.

The texts hold no number, e-mail or address, so through `ENGLISH` these tests see the name and
booking rules alone. Every name is fictional.
"""

import re
from collections.abc import Iterable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.lang.en.names import (
    COMMON_WORD_NAMES,
    NOT_NAMES,
    find_patterns,
)
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.masker import mask_text
from voxrelay.pii.text import en_casefold

WORD_RE = re.compile(r"[^\W\d_]+")


def _mask(text: str, llm: Iterable[str] = ()) -> str:
    return mask_text(text, llm, pack=ENGLISH).text


def _words(text: str) -> list[str]:
    return [en_casefold(word) for word in WORD_RE.findall(text) if word != "NAME"]


# ---------------------------------------------------------------------------------------------
# Leaks


def test_my_name_is_masks_both_parts_at_every_occurrence() -> None:
    text = "My name is Oliver Brandt. Oliver will call. BRANDT and brandt, oliver."

    assert _mask(text) == ("My name is [NAME] [NAME]. [NAME] will call. [NAME] and [NAME], [NAME].")


def test_this_is_x_speaking() -> None:
    text = "Hello, this is Megan speaking. Megan here, megan."

    assert _mask(text) == "Hello, this is [NAME] speaking. [NAME] here, [NAME]."


def test_its_will_hartley_spelled_and_mr_hartley() -> None:
    text = "It's Will Hartley, that's H A R T L E Y. Thanks Mr Hartley, I will check."

    assert _mask(text) == ("It's [NAME] [NAME], that's [NAME]. Thanks Mr [NAME], I will check.")


def test_this_is_full_name_at_a_sentence_start() -> None:
    text = "This is Priya Nandakumar. Priya will call back."

    assert _mask(text) == "This is [NAME] [NAME]. [NAME] will call back."


def test_speak_to_dr_x() -> None:
    assert _mask("Could I speak to Dr. Okafor? Okafor is out.") == (
        "Could I speak to Dr. [NAME]? [NAME] is out."
    )


def test_possessive_stays_outside_the_mask() -> None:
    assert _mask("My name is Oliver. Oliver's account.") == "My name is [NAME]. [NAME]'s account."
    assert _mask("Oliver's account", ["Oliver"]) == "[NAME]'s account"


def test_call_me_x() -> None:
    assert _mask("Please call me Liz. Liz is fine.") == "Please call me [NAME]. [NAME] is fine."


def test_nato_spelling_after_my_surname_is_spelled() -> None:
    text = "my surname is spelled S as in Sam, M as in Mike, I as in India, T, H"

    assert _mask(text) == (
        "my surname is spelled [NAME] as in [NAME], [NAME] as in [NAME], [NAME] as in [NAME], "
        "[NAME]"
    )


def test_codeword_that_is_also_a_strong_name() -> None:
    text = "Mike speaking. My surname: M as in Mike, A, R, K."

    assert _mask(text) == "[NAME] speaking. My surname: [NAME] as in [NAME], [NAME]."


def test_hyphenated_pattern_name_and_its_parts() -> None:
    text = "My name is Anna Smith-Jones. I'm Smith-Jones, Jones here."

    assert _mask(text) == "My name is [NAME] [NAME]. I'm [NAME], [NAME] here."


def test_weak_name_masks_only_its_own_occurrence() -> None:
    text = "I'm Oliver, calling about the order. Oliver said it was late."

    assert _mask(text) == "I'm [NAME], calling about the order. Oliver said it was late."
    assert _mask(text, ["Oliver"]) == (
        "I'm [NAME], calling about the order. [NAME] said it was late."
    )


def test_masking_masked_text_changes_nothing() -> None:
    text = "It's Will Hartley, that's H A R T L E Y. My name is Oliver Brandt, S as in Sam."

    once = _mask(text)

    assert _mask(once) == once


# ---------------------------------------------------------------------------------------------
# Protections


@pytest.mark.parametrize(
    "text",
    [
        "this is Tuesday",
        "this is great",
        "I'm Sorry about that.",
        "I'm calling about my order.",
        "Can we do May 5th?",
        "Sometime in May would suit.",
        "I will call back.",
        "Mark the date.",
        "Thank you, sir.",
        "OK",
        "This is Tuesday at four, is that OK?",
        "We sell A B C batteries.",
    ],
)
def test_protected(text: str) -> None:
    assert _mask(text) == text


def test_common_word_names_from_the_llm_stay_lower_case_words() -> None:
    assert _mask("I will check, Will.", ["Will"]) == "I will check, [NAME]."
    assert _mask("Mark the date.", ["Mark"]) == "[NAME] the date."  # over-masking, accepted
    assert _mask("I may come, she said.", ["May"]) == "I may come, she said."


def test_calendar_names_from_the_llm_stay_dates() -> None:
    text = "May Brandt called. See you in May, on May 5th. Mrs May agreed."

    assert _mask(text, ["May", "Brandt"]) == (
        "[NAME] [NAME] called. See you in May, on May 5th. Mrs [NAME] agreed."
    )


# ---------------------------------------------------------------------------------------------
# Properties

FIRST = ("Oliver", "Megan", "Priya", "Tobias", "Ingrid", "Kwame", "Saoirse", "Dmitri", "Leona")
LAST = ("Brandt", "Nandakumar", "Okafor", "Hartley", "Lindqvist", "Vasquez", "Ashdown", "Pellow")
STRONG_TEMPLATES = (
    "My name is {first} {last}.",
    "my name's {first} {last}, thanks.",
    "The name's {last}.",
    "Hello, this is {first} {last} speaking.",
    "This is {first} {last}.",
    "{first} {last} speaking, how can I help?",
    "Could I speak to Mr {last}?",
    "Is that Dr. {last}?",
    "You're speaking with {first} {last} today.",
    "Just call me {first}.",
    "My surname is {last} and my first name is {first}.",
    "It's {first} {last} from the bank.",
    "Mrs {first} {last} rang.",
)


@given(st.sampled_from(STRONG_TEMPLATES), st.sampled_from(FIRST), st.sampled_from(LAST))
def test_strong_template_names_are_masked_at_every_occurrence(
    template: str, first: str, last: str
) -> None:
    intro = template.format(first=first, last=last)
    text = f"{intro} Later {first} rang, then {last.upper()} and {last.lower()}, {first.lower()}."
    used = {en_casefold(word) for word in WORD_RE.findall(template.format(first=first, last=last))}
    planted = {en_casefold(name) for name in (first, last)} & used

    masked = _mask(text)

    assert not planted & set(_words(masked))


STARTERS = ("The", "I", "We", "You", "It", "This", "That", "Yes", "So", "Well", "Okay", "Sure")
COMMON = (
    "order", "account", "is", "was", "the", "a", "to", "for", "with", "speaking", "calling",
    "this", "my", "name", "call", "me", "speak", "about", "late", "great", "fine", "sorry",
    "today", "tomorrow", "here", "from", "it's", "i'm", "and", "will", "may", "mark", "back",
    "please", "thanks", "delivery", "refund", "parcel", "number", "that's", "spelled", "a", "b",
)  # fmt: skip


@given(
    st.lists(
        st.tuples(st.sampled_from(STARTERS), st.lists(st.sampled_from(COMMON), max_size=12)),
        min_size=1,
        max_size=6,
    )
)
def test_sentences_of_common_words_have_no_strong_pattern(
    sentences: list[tuple[str, list[str]]],
) -> None:
    text = " ".join(" ".join([start, *rest]) + "." for start, rest in sentences)

    # `my name is order` is the lower-case pattern: only the words right after it may be names
    assert set(find_patterns(text).strong) <= _after_lower_cue(text)


LOWER_CUE_RE = re.compile(r"\b(?:my name is|my name's|name's)((?: [\w']+){1,3})")


def _after_lower_cue(text: str) -> set[str]:
    return {word for found in LOWER_CUE_RE.finditer(text) for word in found.group(1).split()}


@given(st.sampled_from(("order", "parcel", "refund", "delivery", "invoice")))
def test_weak_im_x_masks_only_that_occurrence(word: str) -> None:
    text = f"I'm {word.capitalize()} and later {word} again."

    masked = _mask(text)

    assert masked == f"I'm [NAME] and later {word} again."


def test_lists_are_lower_case_words_and_fictional_names_are_not_on_them() -> None:
    for name in (*FIRST, *LAST):
        assert en_casefold(name) not in NOT_NAMES
        assert en_casefold(name) not in COMMON_WORD_NAMES
