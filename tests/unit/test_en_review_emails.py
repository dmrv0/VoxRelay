"""Leak review fixes in the English e-mail rules (`voxrelay.pii.lang.en.emails`).

Each case is a silent leak the review found: the address survived `mask_text(..., pack=ENGLISH)`
and `verify_masked` passed. They are checked through the engine and at module level. Every
address is fictional.
"""

import pytest

from voxrelay.pii.lang.en.emails import detect_emails
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.masker import mask_text, verify_masked
from voxrelay.pii.text import en_casefold


def _masked(text: str) -> str:
    out = mask_text(text, (), pack=ENGLISH, reference_year=2027).text
    verify_masked(out, 2027, pack=ENGLISH)
    return out


def _emails(text: str) -> list[str]:
    return [text[span.start : span.end] for span in detect_emails(text)]


@pytest.mark.parametrize(
    ("text", "address"),
    [
        ("it's johnsmith at, uh, gmail dot com", "johnsmith at, uh, gmail dot com"),
        ("it's johnsmith at um gmail dot com", "johnsmith at um gmail dot com"),
        ("it's johnsmith at, er, example dot com", "johnsmith at, er, example dot com"),
        ("It's jsmith at g mail dot com", "jsmith at g mail dot com"),
        ("It's jsmith at gee mail dot com", "jsmith at gee mail dot com"),
        ("It's jsmith at g mail", "jsmith at g mail"),
        ("It's jsmith at example dot c o m", "jsmith at example dot c o m"),
        ("It's jsmith at example dot n e t thanks", "jsmith at example dot n e t"),
        ("It's jsmith at example dot co dot u k", "jsmith at example dot co dot u k"),
    ],
)
def test_dictated_address_leaks(text: str, address: str) -> None:
    assert address in _emails(text)
    assert "jsmith" not in _masked(text)
    assert "johnsmith" not in _masked(text)


def test_word_before_a_spelling_cue_that_ends_in_an_address() -> None:
    text = "my email's jsmith, that's j-s-m-i-t-h, at gmail dot com"

    assert _emails(text) == ["jsmith, that's j-s-m-i-t-h, at gmail dot com"]
    out = _masked(text)
    assert "jsmith" not in en_casefold(out)
    assert "j-s-m" not in out


@pytest.mark.parametrize(
    "text",
    [
        "my email's jsmith, spelled j s m i t h, at example dot com",
        "the email is jsmith, that is j s m i t h at gmail dot com",
    ],
)
def test_other_spelling_cues_before_an_address(text: str) -> None:
    assert "jsmith" not in _masked(text)


@pytest.mark.parametrize(
    ("text", "address"),
    [
        ("the email, that's jsmith at gmail dot com", "jsmith at gmail dot com"),
        ("tomorrow, that's jsmith at gmail dot com", "jsmith at gmail dot com"),
        ("by four, that's jsmith at gmail dot com", "jsmith at gmail dot com"),
    ],
)
def test_no_word_before_the_cue_that_no_local_part_holds(text: str, address: str) -> None:
    assert _emails(text) == [address]


@pytest.mark.parametrize(
    "text",
    [
        "Let's meet at, uh, four o'clock.",
        "I looked at g mail settings",
        "It's at example dot c o m p a n y",
        "That's the C O M department at four",
        "Call me, that's j s m i t h, tomorrow",
    ],
)
def test_no_address_without_a_believable_domain(text: str) -> None:
    assert _emails(text) == []
