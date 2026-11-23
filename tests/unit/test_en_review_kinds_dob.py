"""Leak review: English birth dates that survived `mask_text` and passed `verify_masked`.

Every case goes through the whole pipeline with the English pack (fictional dates only): the
value must be gone and the masked text must verify clean.
"""

import pytest

from tests.unit.test_en_kinds import masked as kind_masked
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.masker import mask_text, verify_masked

YEAR = 2027


def masked(text: str) -> str:
    """`text` through the whole pipeline; the result must verify clean."""
    out = mask_text(text, (), pack=ENGLISH, reference_year=YEAR).text
    verify_masked(out, YEAR, pack=ENGLISH)
    return out


def assert_gone(text: str, *values: str) -> str:
    out = masked(text)
    for value in values:
        assert value.casefold() not in out.casefold(), out
    return out


@pytest.mark.parametrize(
    ("text", "values"),
    [
        (
            "Can I take your date of birth please? Yes, it's the nineteenth of June nineteen "
            "ninety.",
            ("nineteenth", "June", "ninety"),
        ),
        ("And your date of birth? Nineteenth of June, nineteen ninety.", ("June", "ninety")),
        ("my date of birth's June 19th 1990", ("19th", "1990")),
        ("date of birth is nineteen six ninety", ("nineteen", "six", "ninety")),
        ("date of birth is 19 June 90", ("19", "June", "90")),
        ("Born nineteenth of June nineteen ninety", ("nineteenth", "ninety")),
        ("born nineteenth of June nineteen ninety", ("nineteenth", "ninety")),
        ("d o b nineteen oh six ninety", ("oh six", "ninety")),
        ("date of birth is the 5th of May 85", ("5th", "85")),
        ("date of birth is nineteenth June, ninety", ("June", "ninety")),
        ("Date of birth, oh five, oh three, eighty five", ("oh five", "oh three", "eighty")),
        ("Date of birth please. Sure, one nine oh six one nine nine oh.", ("nine nine oh",)),
        ("Can I confirm your date of birth? Uh, yeah, nineteen, six, ninety.", ("ninety",)),
        ("I was born on the fifth of March two thousand and five", ("two thousand",)),
        ("my DOB is the fifth of March oh five", ("oh five",)),
        ("I was born in eighty five", ("eighty five",)),
        (
            "For security, can I take your date of birth and the first line of your address? "
            "It's the 19th of June 1990 and 12 Station Road.",
            ("1990", "19th"),
        ),
    ],
)
def test_a_birth_date_after_an_explicit_cue_is_masked(text: str, values: tuple[str, ...]) -> None:
    out = assert_gone(text, *values)

    assert "[DOB]" in out


@pytest.mark.parametrize(
    "text",
    [
        "I was born here, so March 5th works",
        "date of birth. Next Tuesday, 5 March 2027",
        "my date of birth is on the form, but Tuesday at four works",
        "I was born in Leeds, can I book March 5th?",
        "date of birth? I'll call you back on Friday the 5th",
    ],
)
def test_a_booking_after_a_cue_and_a_stop_word_is_kept(text: str) -> None:
    assert "[DOB]" not in masked(text)


def test_the_birthday_rule_is_unchanged() -> None:
    assert masked("my birthday is March 5th") == "my birthday is March 5th"
    assert "[DOB]" in masked("my birthday is 5 March 1985")


@pytest.mark.parametrize(
    "text",
    [
        "What is your date of birth? Can we do on 03/05/2027 at 10?",
        "Date of birth. We could do 5 March then.",
        "I was born here! Could 12 June work?",
    ],
)
def test_past_a_sentence_end_only_fillers_lead_to_the_date(text: str) -> None:
    assert "[DOB]" not in masked(text)


@pytest.mark.parametrize(
    "text",
    [
        "What is your date of birth? Okay, on 03/05/2027 at 10 it is.",
        "Date of birth? Yes, the 5th of March twenty twenty seven works.",
    ],
)
def test_past_a_sentence_end_a_date_in_the_call_year_is_a_booking(text: str) -> None:
    assert "[DOB]" not in masked(text)


def test_past_a_sentence_end_an_earlier_year_is_a_birth_date() -> None:
    out = assert_gone("Date of birth? Yes, the 5th of March twenty twenty", "twenty")

    assert "[DOB]" in out
    assert masked("DOB 05/03/2027") == "DOB [DOB]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("date of birth is 5 March 1985 of course", "date of birth is [DOB] of course"),
        ("date of birth 1985. 12 people came", "date of birth [DOB]. 12 people came"),
        ("date of birth 1985 (12 kids)", "date of birth [DOB] (12 kids)"),
        ("date of birth 5 Mar. 1985", "date of birth [DOB]"),
        ("date of birth 19.06.1990", "date of birth [DOB]"),
        ("dob 1 2 3 4 5 6 7 8 9 1 2 3 4", "dob [DOB] 4"),
    ],
)
def test_a_run_stops_at_a_sentence_end_another_mark_or_twelve_parts(
    text: str, expected: str
) -> None:
    assert kind_masked(text) == expected


@pytest.mark.parametrize(
    ("text", "dob"),
    [
        ("What is your date of birth? Okay, the 12th of April at quarter to five it is.", False),
        ("What is your date of birth? Okay, April 12 at ten.", False),
        ("What is your date of birth? Sure, June 19th, 90.", True),
        ("What is your date of birth? Sure, 19 6 90.", True),
    ],
)
def test_past_a_sentence_end_the_date_needs_a_year(text: str, *, dob: bool) -> None:
    assert ("[DOB]" in masked(text)) is dob
