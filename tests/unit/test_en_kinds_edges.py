"""Branch-level cases for the English kinds: NI numbers, postcodes, ZIP codes, addresses.

Synthetic, fictional values only.
"""

import pytest

from tests.unit.test_en_kinds import masked
from voxrelay.pii.lang.en.kinds import kind_spans
from voxrelay.pii.lang.en.kinds_codes import keyword_before, postcode_end
from voxrelay.pii.model import Detector, PiiType, Region, Span

YEAR = 2027


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("QQ123456C", "[NINO]"),
        ("qq-12-34-56-c", "[NINO]"),
        ("AB 123456 D, thanks", "[NINO], thanks"),
        ("my NI number is AB 12 34 56", "my NI number is [NINO]"),
        ("N I number double Q one two three four five six D", "N I number [NINO]"),
        ("NINO: GB123456A", "NINO: [NINO]"),
        (
            "my national insurance number is AB123456 thanks",
            "my national insurance number is [NINO] thanks",
        ),
        (
            "national insurance, it is O A one two three four five six B",
            "national insurance, it is [NINO]",
        ),
        ("it is OH 00 00 00 A", "it is [NINO]"),
        ("national insurance oh A one two three four five six B", "national insurance [NINO]"),
    ],
)
def test_ni_numbers(text: str, expected: str) -> None:
    assert masked(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "GB123456A",  # a prefix HMRC never issues, no keyword
        "AB 12 34 56",  # no suffix, no keyword
        "QQ 12 34 56 7 C",  # seven digits
        "ABC123456D",
        "NI number is twelve. Later we spoke about AB123456 at length in the meeting notes here",
    ],
)
def test_ni_near_shapes_without_a_keyword_stay(text: str) -> None:
    assert masked(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("post code m one one a e", "post code [POSTCODE]"),
        ("postcode B thirty three eight T H", "postcode [POSTCODE]"),
        ("postcode S O one four three A B", "postcode [POSTCODE]"),  # spoken O read as 0
        ("postcode O L one one A A", "postcode [POSTCODE]"),
        ("my postcode is A oh A one A A", "my postcode is [POSTCODE]"),
        ("postal code ec1a 1bb", "postal code [POSTCODE]"),
        ("my postcode is S W one A one double A", "my postcode is [POSTCODE]"),
        ("M1 1AE", "[POSTCODE]"),
        ("B33 8TH.", "[POSTCODE]."),
        ("EC1A 1BB", "[POSTCODE]"),
        ("zip 90210-1234", "zip [POSTCODE]"),
        ("zipcode 902101234", "zipcode [POSTCODE]"),
        ("zip code nine oh two one oh dash one two three four", "zip code [POSTCODE]"),
        ("my zip is 90210 and phone 5", "my zip is [POSTCODE] and phone 5"),
    ],
)
def test_postcodes_and_zip_codes(text: str, expected: str) -> None:
    assert masked(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "m1 1ae",  # lower case needs the keyword
        "S W one A, one A A",  # spoken needs the keyword
        "postcode is one double A",
        "zip code 123456",  # six digits are not a ZIP
        "90210",  # no keyword
        "zip it, we said, and then much later on the number 90210 came up",
    ],
)
def test_postcode_shapes_that_stay(text: str) -> None:
    assert masked(text) == text


def test_postcode_ok_reads_a_zero_as_o_only_where_it_helps() -> None:
    assert postcode_end("S 0 1 4 3 A B", 0) == len("S 0 1 4 3 A B")  # `SO14 3AB`
    assert postcode_end("SW10 1AA", 0) == len("SW10 1AA")
    assert postcode_end("A oh A 1 A A", 0) == len("A oh A 1 A A")  # `A0A 1AA`
    assert postcode_end("0 0 1 1AA", 0) == len("0 0 1 1AA")  # `O01 1AA`
    assert postcode_end("S W", 0) is None


def test_keyword_before_needs_a_keyword_before_the_position() -> None:
    assert not keyword_before([10], [0, 10, 20], 5)
    assert keyword_before([0], [0, 10, 20], 20)


def test_a_code_overlapping_a_protected_span_that_reaches_outside_it_is_dropped() -> None:
    text = "QQ 12 34 56 C at"

    assert kind_spans(text, (), YEAR, (Region(12, 16),)) == ()
    assert kind_spans(text, (), YEAR, (Region(0, 16),)) == ()


def test_a_protected_span_wholly_inside_a_code_does_not_drop_it() -> None:
    assert masked("SW1A 1AM") == "[POSTCODE]"
    assert masked("my postcode is b3 2pm") == "my postcode is [POSTCODE]"


def test_a_code_is_cut_around_a_taken_span() -> None:
    text = "QQ 12 34 56 C"
    taken = (Span(3, 11, PiiType.NUMBER, Detector.CONTEXT),)

    spans = kind_spans(text, taken, YEAR)

    assert [(s.start, s.end, s.type) for s in spans] == [
        (0, 2, PiiType.NINO),
        (12, 13, PiiType.NINO),
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("42 Elm Dr, Leeds", "[ADDRESS]"),
        ("I live on Larchmont Road", "I live on [ADDRESS]"),
        ("my address is 42 larchmont road", "my address is [ADDRESS]"),
        ("deliver to the high street please", "deliver to the [ADDRESS] please"),
        ("send it to elm dr", "send it to [ADDRESS]"),
        ("42 Larchmont Road, Oldham OL1 1AA", "[ADDRESS] [POSTCODE]"),
        ("42 Larchmont Road, Oldham, S W one A, one A A thanks", "[ADDRESS] thanks"),
        ("12 St Mary's Road", "[ADDRESS]"),
        ("Apt 4B, 221 Baker Street, London", "[ADDRESS]"),
        ("Floor 2, Flat 3, 7 Rowan Close", "[ADDRESS]"),
        ("42 Larchmont Road, Flat 3, Oldham", "[ADDRESS]"),
        ("42 Larchmont Road Flat 3 Unit 4 Suite 5", "[ADDRESS] Suite 5"),
        ("42 Larchmont Road, Newton Abbot Devon England", "[ADDRESS] England"),
        ("I live at forty two Church Hill Road", "I live at [ADDRESS]"),
        ("on 5th Avenue", "on [ADDRESS]"),
        ("12-14 Rowan Close", "[ADDRESS]"),
        ("Larchmont Road Tuesday at four", "[ADDRESS] Tuesday at four"),
        ("42 Elm St. Thanks", "[ADDRESS]. Thanks"),
        ("42 Elm St. is nice", "[ADDRESS]. is nice"),
        ("meet at 22 Baker Street at 4 pm", "meet at [ADDRESS] at 4 pm"),
        ("Larchmont Road. Rowan Close", "[ADDRESS]. [ADDRESS]"),
        ("42 Larchmont Road Unit", "[ADDRESS] Unit"),
        ("42 Larchmont Road, Stoke-on-Trent Mews", "[ADDRESS]"),
        ("I'm 42. Larchmont Road is near", "I'm 42. [ADDRESS] is near"),
        ("Flat. 7 Rowan Close", "Flat. [ADDRESS]"),
    ],
)
def test_addresses(text: str, expected: str) -> None:
    assert masked(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "see you on 5 March, Street parking is free",  # a comma ends the date
        "Tuesday Street party",
        "Hello. Road works",
        "Then Road works start",
        "I saw St Mary today",
        "Ask St Mary",
        "she will drive",
        "we live close to it",
    ],
)
def test_no_address(text: str) -> None:
    assert masked(text) == text


def test_an_address_is_cut_around_a_taken_house_number() -> None:
    text = "I live at 42 Larchmont Road"
    taken = (Span(10, 12, PiiType.NUMBER, Detector.CONTEXT),)

    spans = kind_spans(text, taken, YEAR)

    assert [(s.start, s.end, s.type) for s in spans] == [(13, 27, PiiType.ADDRESS)]


def test_an_address_wholly_taken_leaves_no_span() -> None:
    taken = (Span(0, 15, PiiType.EMAIL, Detector.REGEX),)

    assert kind_spans("Larchmont Road", taken, YEAR) == ()


def test_a_protected_house_number_right_before_a_street_name_is_taken_over() -> None:
    text = "4 Larchmont Road"  # `at 4 larchmont road`: the street word is within two tokens

    spans = kind_spans(text, (), YEAR, (Region(0, 1),))

    assert [(s.start, s.end) for s in spans] == [(0, 16)]


def test_a_protected_house_number_further_from_the_street_word_is_left_out() -> None:
    text = "4 Old Larchmont Road"

    spans = kind_spans(text, (), YEAR, (Region(0, 1),))

    assert [(s.start, s.end) for s in spans] == [(2, 20)]


def test_a_month_street_name_after_a_house_number_is_an_address() -> None:
    assert masked("42 March Street") == "[ADDRESS]"


def test_a_protected_street_word_ends_nothing() -> None:
    assert kind_spans("Larchmont Road", (), YEAR, (Region(10, 14),)) == ()


def test_a_protected_extender_is_left_out() -> None:
    text = "Flat 3, 7 Rowan Close, Flat 9"

    spans = kind_spans(text, (), YEAR, (Region(0, 4), Region(23, 27)))

    assert [(s.start, s.end) for s in spans] == [(8, 21)]


def test_the_keyword_counts_only_before_and_within_eight_tokens() -> None:
    far = "my address is one two three four five six seven eight nine larchmont road"

    assert masked(far) == far
    assert masked("larchmont road is my address") == "larchmont road is my address"
