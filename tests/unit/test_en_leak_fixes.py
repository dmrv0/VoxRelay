"""English leaks found by the module agents and the property tests, each fixed test first (pure).

Every value is fictional: made-up sort codes, house numbers and streets.
"""

import pytest

from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.lang.en.temporal import protected_in
from voxrelay.pii.masker import mask_text, verify_masked

YEAR = 2027


def _mask(text: str) -> str:
    masked = mask_text(text, (), pack=ENGLISH, reference_year=YEAR).text
    verify_masked(masked, YEAR, pack=ENGLISH)
    return masked


def _protected(text: str) -> list[str]:
    return [text[region.start : region.end] for region in protected_in(text)]


# ---------------------------------------------------------------------------------------------
# (a) a keyword right before a date-shaped digit group wins over the date protection


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("my sort code is 20-01-15", "my sort code is [NUMBER]"),
        ("sort code 20-01-15, thanks", "sort code [NUMBER], thanks"),
        ("Sort code: 20.01.15", "Sort code: [NUMBER]"),
        ("sort code is twenty oh one fifteen", "sort code is [NUMBER]"),
        ("my account number is 20/01/2027", "my account number is [NUMBER]"),
        ("account 20 01 2027 please", "account [NUMBER] please"),
        ("the card number 12/05/2027 is mine", "the card number [NUMBER] is mine"),
        ("my phone number is 20.01.2027", "my phone number is [NUMBER]"),
        ("phone 20-01-2027", "phone [NUMBER]"),
        ("reference number: 12/05/2027", "reference number: [NUMBER]"),
    ],
)
def test_a_keyword_right_before_a_date_shape_masks_it(text: str, masked: str) -> None:
    assert _mask(text) == masked


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("see you on 20/01/2027 at 4", "20/01/2027 at 4"),
        ("the number of visits on 20/01/2027 was fine", "20/01/2027"),
        ("I paid by card on 12/05/2027", "12/05/2027"),
        ("my account was opened 20/01/2027", "20/01/2027"),
        ("call the phone line in 2 days", "in 2 days"),
    ],
)
def test_a_date_not_right_after_a_keyword_stays_protected(text: str, kept: str) -> None:
    assert kept in _protected(text)
    assert _mask(text) == text


# ---------------------------------------------------------------------------------------------
# (b) a street word right after a protected calendar word that follows a house number


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("I live at 42 March Street.", "I live at [ADDRESS]."),
        ("it is 7 June Road, Oldham", "it is [ADDRESS]"),
        ("send it to 12 Tuesday Lane please", "send it to [ADDRESS] please"),
        ("my address is 9 august avenue", "my address is [ADDRESS]"),
    ],
)
def test_a_calendar_street_name_after_a_house_number_is_an_address(text: str, masked: str) -> None:
    assert _mask(text) == masked


@pytest.mark.parametrize(
    "text",
    [
        "see you 5 March, Street parking is free",
        "on the 5th of March Street works start",
        "Tuesday Street party",
        "we meet on 4 March. Road closures apply",
        "I live in Leeds, we can meet 4 March in the afternoon",
    ],
)
def test_a_calendar_word_without_house_number_and_street_stays_a_date(text: str) -> None:
    assert "[ADDRESS]" not in _mask(text)


# ---------------------------------------------------------------------------------------------
# (c) `at 22` is a house number when a street word follows within two tokens


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("I live at 22 baker street", "I live at [ADDRESS]"),
        ("my address is at 3 high street, thanks", "my address is at [ADDRESS], thanks"),
        ("I live at 22 Baker Street", "I live at [ADDRESS]"),
    ],
)
def test_at_a_house_number_before_a_street_is_an_address(text: str, masked: str) -> None:
    assert _mask(text) == masked


@pytest.mark.parametrize(
    "text",
    [
        "I live in Leeds, can you come at 4, church road is closed",
        "can you come at 4 tomorrow",
        "come at 4 pm, the road is closed",
    ],
)
def test_a_booked_hour_without_a_street_right_after_stays_protected(text: str) -> None:
    masked = _mask(text)

    assert "[ADDRESS]" not in masked
    assert "4" in masked


# ---------------------------------------------------------------------------------------------
# (d) found by the property tests: a sort code or an account number read back in pieces


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("My sort code is 12-34, got it, 56.", "My sort code is [NUMBER]."),
        ("My sort code is one two, three four, got it, five six.", "My sort code is [NUMBER]."),
        ("My sort code is one two one two, got it, one two.", "My sort code is [NUMBER]."),
        ("My account number is 3192, got it, 6407.", "My account number is [NUMBER]."),
        ("account 31 92, okay, so, 64 07 please", "account [NUMBER] please"),
    ],
)
def test_a_number_read_back_in_pieces_near_its_keyword_is_masked(text: str, masked: str) -> None:
    assert _mask(text) == masked


@pytest.mark.parametrize(
    "text",
    [
        "My sort code is 12, got it, 34.",
        "account 12, got it, 345 and that is all",
        "I have 12 items, got it, 34 more in the box",
    ],
)
def test_too_few_digits_read_back_stay(text: str) -> None:
    assert _mask(text) == text


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        (
            "Call me back on two one two five five five, got it, oh one double oh.",
            "Call me back on [PHONE].",
        ),
        (
            "Call me back on oh seven seven double oh, got it, nine double oh one oh one.",
            "Call me back on [PHONE].",
        ),
        ("Call me back on 212 555, got it, 0100.", "Call me back on [PHONE]."),
        (
            "My account number is one oh double oh, got it, oh oh oh oh.",
            "My account number is [NUMBER].",
        ),
    ],
)
def test_got_it_inside_a_dictated_number_is_a_pause(text: str, masked: str) -> None:
    assert _mask(text) == masked
