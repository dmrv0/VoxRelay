"""English pack: validated numbers (`voxrelay.pii.lang.en.detect`, pure, synthetic).

Fictional values only: NANP `555-01xx`, Ofcom drama numbers `07700 900xxx`, the test card
`4111 ...`, the never-issued SSN `123-45-6789`.
"""

import pytest

from tests.support import imported_roots
from voxrelay.pii.lang.en import detect
from voxrelay.pii.lang.en.detect import (
    Detected,
    DigitRun,
    classify_digits,
    detect_all,
    digit_groups,
    fillers_between,
    joins_digits,
    scan_numbers,
    united_with_emails,
)
from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.temporal import protected_ranges
from voxrelay.pii.model import Detector, PiiType, Span

PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}
CARD_DIGITS = 16
SSN_DIGITS = 9
NANP_DIGITS = 10
CAPPED_DIGITS = 40


def _whole(text: str, kind: PiiType, detector: Detector = Detector.REGEX) -> tuple[Span, ...]:
    return (Span(0, len(text), kind, detector),)


def _covered(text: str, fragment: str, kind: PiiType) -> bool:
    start = text.index(fragment)
    end = start + len(fragment)
    return any(
        span.start <= start and end <= span.end and span.type is kind
        for span in detect_all(text).validated
    )


def _touched(text: str, fragment: str) -> bool:
    start = text.index(fragment)
    end = start + len(fragment)
    return any(span.start < end and start < span.end for span in detect_all(text).validated)


# ---------------------------------------------------------------------------------------------
# classify_digits


@pytest.mark.parametrize(
    ("digits", "expected"),
    [
        ("4111111111111111", (PiiType.CARD, Detector.LUHN)),
        ("4222222222222", (PiiType.CARD, Detector.LUHN)),
        ("2125550147", (PiiType.PHONE, Detector.REGEX)),
        ("12125550147", (PiiType.PHONE, Detector.REGEX)),
        ("07700900123", (PiiType.PHONE, Detector.REGEX)),
        ("447700900123", (PiiType.PHONE, Detector.REGEX)),
        ("4402079460018", (PiiType.PHONE, Detector.REGEX)),
        ("0800123456", (PiiType.PHONE, Detector.REGEX)),
        ("123456789", None),
        ("4111111111111112", None),
        ("1235550147", None),
        ("12345", None),
        ("1" * 20, None),
    ],
)
def test_classify_digits(digits: str, expected: tuple[PiiType, Detector] | None) -> None:
    assert classify_digits(digits) == expected


def test_classify_ssn_only_when_asked() -> None:
    assert classify_digits("123456789", ssn=True) == (PiiType.SSN, Detector.REGEX)
    assert classify_digits("666123456", ssn=True) is None
    assert classify_digits("123456789") is None


def test_classify_iban_needs_its_country() -> None:
    digits = "89370400440532013000"

    assert classify_digits(digits, country="DE") == (PiiType.IBAN, Detector.IBAN_MOD97)
    assert classify_digits(digits, country="FR") is None
    assert classify_digits(digits) is None


# ---------------------------------------------------------------------------------------------
# written numbers


def test_written_card_and_phone_in_one_text() -> None:
    text = "card 4111 1111 1111 1111, phone (212) 555-0147"

    scan = scan_numbers(text)

    assert scan.validated == (
        Span(5, 24, PiiType.CARD, Detector.LUHN),
        Span(32, 46, PiiType.PHONE, Detector.REGEX),
    )
    assert scan.leftovers == ()


def test_written_card_with_dashes() -> None:
    text = "4111-1111-1111-1111"

    assert detect_all(text).validated == _whole(text, PiiType.CARD, Detector.LUHN)


@pytest.mark.parametrize(
    "phone",
    [
        "+1 (212) 555-0147",
        "+44 7700 900123",
        "(212) 555-0147",
        "212-555-0147",
        "212.555.0147",
        "212 - 555 - 0147",
        "2125550147",
        "1-800-555-0199",
        "07700 900123",
        "020 7946 0018",
        "+44 (0)20 7946 0018",
        "0800 123 456",
    ],
)
def test_written_phone_forms_include_their_leaders(phone: str) -> None:
    assert detect_all(phone).validated == _whole(phone, PiiType.PHONE)


def test_leaders_after_an_unclaimed_group() -> None:
    text = "12 then (212) 555-0147"

    (span,) = detect_all(text).validated
    assert text[span.start : span.end] == "(212) 555-0147"


@pytest.mark.parametrize("ssn", ["123-45-6789", "123 45 6789"])
def test_written_ssn_grouping(ssn: str) -> None:
    assert detect_all(ssn).validated == _whole(ssn, PiiType.SSN)


@pytest.mark.parametrize(
    "text", ["123456789", "123-45 6789", "666-12-3456", "123-00-6789", "12-345-6789", "123.45.6789"]
)
def test_other_nine_digit_shapes_are_not_ssn(text: str) -> None:
    scan = scan_numbers(text)

    assert scan.validated == ()
    (leftover,) = scan.leftovers
    assert len(leftover.digits) == SSN_DIGITS


def test_written_iban_span_includes_the_country() -> None:
    text = "IBAN DE89 3704 0044 0532 0130 00"

    assert detect_all(text).validated == (Span(5, len(text), PiiType.IBAN, Detector.IBAN_MOD97),)


@pytest.mark.parametrize(
    "text", ["IBAN DE88 3704 0044 0532 0130 00", "iban de89 3704 0044 0532 0130 00"]
)
def test_iban_near_misses(text: str) -> None:
    assert all(span.type is not PiiType.IBAN for span in detect_all(text).validated)


@pytest.mark.parametrize(
    ("text", "digit_count"),
    [("4111 1111 1111 1112", CARD_DIGITS), ("123 456 7890", NANP_DIGITS)],
)
def test_near_misses_become_leftovers(text: str, digit_count: int) -> None:
    scan = scan_numbers(text)

    assert scan.validated == ()
    (leftover,) = scan.leftovers
    assert len(leftover.digits) == digit_count


def test_long_digit_run_is_capped_and_stays_leftover() -> None:
    scan = scan_numbers(" ".join(["1234"] * 10))

    assert scan.validated == ()
    (leftover,) = scan.leftovers
    assert len(leftover.digits) == CAPPED_DIGITS


def test_unicode_digits_are_runs() -> None:
    number = "".join(chr(0x660 + int(char)) for char in "2125550147")

    assert scan_numbers(number).validated == _whole(number, PiiType.PHONE)


# ---------------------------------------------------------------------------------------------
# spoken numbers (the leak cases)


def test_spoken_nanp_phone_in_groups() -> None:
    text = "two one two, five five five, oh one four seven"

    assert detect_all(text).validated == _whole(text, PiiType.PHONE)


def test_spoken_uk_mobile_with_double_oh() -> None:
    text = "oh seven seven double oh, nine double oh one two three"

    assert detect_all(text).validated == _whole(text, PiiType.PHONE)


def test_spoken_card_in_groups_of_four() -> None:
    text = "four one one one, one one one one, one one one one, one one one one"

    assert detect_all(text).validated == _whole(text, PiiType.CARD, Detector.LUHN)


def test_spoken_phone_with_fillers_between_groups() -> None:
    text = "two one two, uh, five five five, um okay, oh one four seven"

    assert detect_all(text).validated == _whole(text, PiiType.PHONE)


def test_spoken_phone_with_and_between_groups() -> None:
    text = "it's two one two five five five and oh one four seven"

    assert _covered(text, "two one two five five five and oh one four seven", PiiType.PHONE)


@pytest.mark.parametrize(
    "text",
    [
        "two one two, five five five, oh, one four seven",
        "two one two, five five five, oh oh, one four",
        "two one two. Five five five. Oh. One four seven",
    ],
)
def test_lone_oh_inside_a_dictated_number_is_a_zero(text: str) -> None:
    assert detect_all(text).validated == _whole(text, PiiType.PHONE)


def test_repeated_group_leaves_no_tail() -> None:
    text = "my number is two one two, two one two, five five five, oh one four seven"

    assert _covered(
        text, "two one two, two one two, five five five, oh one four seven", PiiType.PHONE
    )


def test_tail_in_a_protected_span_is_not_absorbed() -> None:
    text = "my number is 212 555 0147 and 4:30 works"

    (span,) = detect_all(text).validated
    assert text[span.start : span.end] == "212 555 0147"


def test_the_rest_of_the_run_joins_the_number() -> None:
    scan = scan_numbers("212 555 0147 123456789")

    assert scan.leftovers == ()
    assert [(span.start, span.end) for span in scan.validated] == [
        (0, len("212 555 0147 123456789"))
    ]


def test_phone_right_before_a_booking_time() -> None:
    text = "call me on 212 555 0147 at 4 pm"

    (span,) = detect_all(text).validated
    assert text[span.start : span.end] == "212 555 0147"
    assert not _touched(text, "4 pm")


@pytest.mark.parametrize("text", ["Oh, I see", "oh oh, that's bad", "five o'clock", "o clock"])
def test_interjections_are_not_digits(text: str) -> None:
    assert [run for run in scan_numbers(text).leftovers if "0" in run.digits] == []


def test_digit_groups_keep_only_zeros_next_to_digits() -> None:
    groups = digit_groups("oh, 5 5 oh and oh o'clock oh")

    assert [group.digits for group in groups] == ["0", "5", "5", "0", "0"]


# ---------------------------------------------------------------------------------------------
# what is never a validated number


@pytest.mark.parametrize(
    "text",
    [
        "Tuesday at 4:30",
        "March 5th 2027",
        "between 2 and 4",
        "it is $1,250 in total",
        "twelve hundred pounds",
        "an order of 3 items",
        "see you 4 pm",
    ],
)
def test_booking_and_amounts_are_not_validated(text: str) -> None:
    assert detect_all(text).validated == ()


def test_runs_do_not_cross_content_words() -> None:
    scan = scan_numbers("212 555 then 0147")

    assert scan.validated == ()
    assert [len(run.digits) for run in scan.leftovers] == [6, 4]


# ---------------------------------------------------------------------------------------------
# helpers


@pytest.mark.parametrize(
    ("gap", "expected"),
    [
        (", uh, ", True),
        (" um ", True),
        (" erm, sorry, ", True),
        (" hmm ", True),
        (" mhm ", True),
        (" yeah okay so ", True),
        (" ok. ", True),
        (" and ", True),
        (" right ", True),
        (", ", True),
        (" uh um er sorry ", False),
        (" then ", False),
        (" uhhhhhhhhhhhhhhhhhhhhhhhhh ", False),
        (": ", False),
        (" [NAME] ", False),
    ],
)
def test_fillers_between(gap: str, expected: bool) -> None:
    text = f"1{gap}2"

    assert fillers_between(text, 1, 1 + len(gap)) is expected


@pytest.mark.parametrize(
    ("gap", "expected"), [("-", True), (" (", True), (", ", True), (" uh ", True), (" at ", False)]
)
def test_joins_digits(gap: str, expected: bool) -> None:
    text = f"1{gap}2"

    assert joins_digits(text, 1, 1 + len(gap)) is expected


def test_united_with_emails() -> None:
    email = Span(10, 30, PiiType.EMAIL, Detector.REGEX)
    phone = Span(0, 12, PiiType.PHONE, Detector.REGEX)
    other = Span(40, 50, PiiType.CARD, Detector.LUHN)

    assert united_with_emails([other, email, phone]) == (
        Span(0, 30, PiiType.EMAIL, Detector.REGEX),
        other,
    )
    assert united_with_emails([phone, other]) == (phone, other)
    assert united_with_emails([]) == ()


def test_detect_all_takes_a_precomputed_copy() -> None:
    text = "call 212 555 0147 at 4 pm"
    norm = normalize_numbers(text)

    assert detect_all(text, norm, protected_ranges(norm)) == detect_all(text)
    assert isinstance(detect_all(text), Detected)


def test_reprs_hide_digits() -> None:
    text = "no 4111 1111 1111 1112 and 212 555 0147"

    assert "123456" not in repr(DigitRun(0, 6, "123456"))
    assert "4111111111111112" not in repr(scan_numbers(text))
    assert "4111" not in repr(detect_all(text))
    assert "2125" not in repr(digit_groups("2125550147"))


def test_detect_module_is_pure() -> None:
    assert not (imported_roots(detect) & PURE_FORBIDDEN)


def test_spoken_time_that_a_number_goes_on_from_through_fillers_is_a_phone() -> None:
    text = "you can reach me at two zero one, uh, two one two, one two one two"

    assert _covered(text, "two zero one, uh, two one two, one two one two", PiiType.PHONE)


def test_written_clock_before_fillers_stays_guarded() -> None:
    text = "Tuesday at 4:30, uh, 555 0147 then"

    assert not _touched(text, "4:30")


def test_guarded_block_before_a_separator_stays_guarded() -> None:
    text = "between 2 and 4, 7 people"

    assert not _touched(text, "between 2 and 4")
