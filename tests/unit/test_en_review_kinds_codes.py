"""Leak review: English NI numbers, ZIP codes and addresses that survived `mask_text` and passed
`verify_masked` (fictional values only: HMRC's `QQ 12 34 56 C`, made-up streets)."""

import pytest

from tests.unit.test_en_review_kinds_dob import assert_gone, masked


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("NI number is QQ, 12, 34, 56, C.", ("QQ", "12", "34", "56")),
        (
            "national insurance number, QQ, one two, three four, five six, C",
            ("one two", "five six"),
        ),
        ("NI number is QQ one two, three four, five six, C", ("three four", "five six")),
        (
            "my national insurance is Q Q, one two, three four, five six, C for Charlie",
            ("five six", "Charlie"),
        ),
        (
            "national insurance number is Alpha Bravo one two three four five six Charlie",
            ("Alpha", "Bravo", "four five six", "Charlie"),
        ),
        (
            "national insurance number is Q for Quebec Q for Quebec one two three four five six "
            "C for Charlie",
            ("Quebec", "four five six", "Charlie"),
        ),
        ("NI number is one, two, three, four, five, six, seven", ("five, six",)),
        ("my NINO is 12 34 56 78", ("34 56",)),
        ("national insurance number, um, QQ 1234567", ("1234567",)),
    ],
)
def test_an_ni_number_after_the_keyword_is_masked(text: str, values: tuple[str, ...]) -> None:
    out = assert_gone(text, *values)

    assert "[NINO]" in out or "[NUMBER]" in out  # the number detector may own a digit run


def test_an_ni_number_without_the_keyword_still_needs_a_valid_shape() -> None:
    assert masked("Alpha Bravo one two three") == "Alpha Bravo one two three"
    assert masked("Delta Force 123456") == "Delta Force 123456"


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("Springfield, IL 62704", ("62704",)),
        ("Apartment 4B, 350 Fifth Avenue, New York, NY 10118", ("10118",)),
        ("send it to Austin, TX 78701-1234 please", ("78701", "1234")),
        ("Beverly Hills, California 90210", ("90210",)),
    ],
)
def test_a_us_state_and_a_zip_is_a_postcode(text: str, values: tuple[str, ...]) -> None:
    out = assert_gone(text, *values)

    assert "[POSTCODE]" in out or "[ADDRESS]" in out


@pytest.mark.parametrize(
    "text",
    [
        "IT 12345 is the ticket",
        "ok 12345",
        "Ok, 12345 then",
        "in 12345 days",
    ],
)
def test_not_a_state_code_is_no_postcode(text: str) -> None:
    assert "[POSTCODE]" not in masked(text)


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("It's 7 privet drive", ("privet",)),
        ("I'm at 7 privet drive", ("privet",)),
        ("we're on 12 acacia avenue now", ("acacia",)),
        ("my address is seven privet drive", ("privet",)),
    ],
)
def test_a_lower_case_address_with_a_house_number_is_masked(
    text: str, values: tuple[str, ...]
) -> None:
    out = assert_gone(text, *values)

    assert "[ADDRESS]" in out


@pytest.mark.parametrize(
    "text",
    [
        "see you at 7 pm",
        "on 7 May then",
        "at 4 on the dot",
        "it's 7 days a week",
        "I'm at 2 of them",
        "there were 3 long road trips",
    ],
)
def test_a_lower_case_phrase_without_a_street_shape_is_kept(text: str) -> None:
    assert "[ADDRESS]" not in masked(text)


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("postcode is bee three three, eight tee aitch", ("three three", "tee aitch")),
        ("my post code's ess oh one four, seven pee zed", ("one four", "pee zed")),
    ],
)
def test_a_postcode_spelled_with_letter_names_is_masked(text: str, values: tuple[str, ...]) -> None:
    out = assert_gone(text, *values)

    assert "[POSTCODE]" in out


def test_letter_names_without_the_keyword_are_words() -> None:
    assert masked("you see, bee three three is a bus") == "you see, bee three three is a bus"
