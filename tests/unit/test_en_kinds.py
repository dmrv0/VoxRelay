"""English pack: NI numbers, postcodes, addresses and birth dates (`voxrelay.pii.lang.en.kinds`).

Leak tests (each value fully covered) and protection tests (booking dates and times untouched).
Synthetic, fictional values only (HMRC's own `QQ 12 34 56 C`, made-up streets).
"""

from collections.abc import Sequence
from itertools import pairwise

import pytest

from voxrelay.pii.lang.en.kinds import kind_spans
from voxrelay.pii.model import Detector, PiiType, Span, placeholder

YEAR = 2027


def masked(text: str, taken: Sequence[Span] = (), year: int | None = YEAR) -> str:
    """`text` with every kind span replaced by its placeholder (spans must not overlap)."""
    spans = kind_spans(text, taken, year)
    for before, after in pairwise(spans):
        assert before.end <= after.start
    for span in sorted(spans, reverse=True):
        text = text[: span.start] + placeholder(span.type) + text[span.end :]
    return text


# Leak tests: one per value shape.


def test_spoken_ni_number_after_the_keyword_is_masked() -> None:
    text = "my National Insurance number is Q Q one two three four five six C"

    assert masked(text) == "my National Insurance number is [NINO]"


def test_written_ni_number_without_a_keyword_is_masked() -> None:
    assert masked("QQ 12 34 56 C") == "[NINO]"


def test_spoken_postcode_after_the_keyword_is_masked() -> None:
    assert masked("postcode S W one A, one A A") == "postcode [POSTCODE]"


def test_written_upper_case_postcode_without_a_keyword_is_masked() -> None:
    assert masked("SW1A 1AA") == "[POSTCODE]"


def test_house_number_street_and_city_are_one_address() -> None:
    assert masked("I live at 42 Larchmont Road, Oldham") == "I live at [ADDRESS]"


def test_flat_before_the_house_number_is_part_of_the_address() -> None:
    assert masked("Flat 3, 7 Rowan Close") == "[ADDRESS]"


def test_spoken_date_of_birth_is_masked() -> None:
    text = "my date of birth is the fifth of March nineteen eighty five"

    assert masked(text) == "my date of birth is [DOB]"


def test_numeric_date_after_dob_is_masked() -> None:
    assert masked("DOB 03/05/1985") == "DOB [DOB]"


def test_spoken_zip_code_is_a_postcode() -> None:
    assert masked("zip code nine oh two one oh") == "zip code [POSTCODE]"


# Protection tests: booking dates and times, titles and ordinary words stay.


def test_an_address_stops_before_a_booking_time() -> None:
    assert masked("Main Street at four pm") == "[ADDRESS] at four pm"


@pytest.mark.parametrize(
    "text",
    [
        "see you March 5th",
        "my birthday is March 5th",
        "Dr Okafor",
        "I saw Dr Okafor yesterday",
        "Ask Dr Okafor about it",
        "the Way we work",
        "The Way we work is simple",
        "There are Road works on Tuesday near the office",
        "Road works on Tuesday",
    ],
)
def test_nothing_is_masked(text: str) -> None:
    assert masked(text) == text


def test_a_birthday_party_in_the_call_year_is_a_booking() -> None:
    text = "birthday party on 5 March 2027"

    assert masked(text, year=YEAR) == text


def test_detectors_and_types() -> None:
    spans = kind_spans("QQ 12 34 56 C and SW1A 1AA", (), YEAR)

    assert [(s.type, s.detector) for s in spans] == [
        (PiiType.NINO, Detector.REGEX),
        (PiiType.POSTCODE, Detector.REGEX),
    ]
    (keyed,) = kind_spans("postcode SW1A 1AA", (), YEAR)
    assert (keyed.type, keyed.detector) == (PiiType.POSTCODE, Detector.CONTEXT)
