"""English pack: the number context rule (`voxrelay.pii.lang.en.context`, pure, synthetic).

Fictional values only (`555-01xx`, the test card `4111 ...`, the never-issued SSN `123-45-6789`).
"""

import pytest

from tests.support import imported_roots
from voxrelay.pii.lang.en import context
from voxrelay.pii.lang.en.context import (
    CONTEXT_AFTER_TOKENS,
    CONTEXT_BEFORE_TOKENS,
    CONTEXT_MIN_DIGITS,
    context_spans,
)
from voxrelay.pii.lang.en.detect import DigitRun, detect_all
from voxrelay.pii.lang.en.temporal import protected_in
from voxrelay.pii.model import Detector, PiiType, Span

PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}


def _spans(text: str) -> tuple[Span, ...]:
    found = detect_all(text)
    return context_spans(text, found.validated, found.leftovers)


def _all(text: str) -> tuple[Span, ...]:
    found = detect_all(text)
    return tuple(sorted([*found.validated, *context_spans(text, found.validated, found.leftovers)]))


def _covered(text: str, fragment: str, kind: PiiType | None = None) -> bool:
    start = text.index(fragment)
    end = start + len(fragment)
    return any(
        span.start <= start and end <= span.end and (kind is None or span.type is kind)
        for span in _all(text)
    )


def _touched(text: str, fragment: str) -> bool:
    start = text.index(fragment)
    end = start + len(fragment)
    return any(span.start < end and start < span.end for span in _all(text))


def test_constants() -> None:
    assert (CONTEXT_MIN_DIGITS, CONTEXT_BEFORE_TOKENS, CONTEXT_AFTER_TOKENS) == (7, 15, 8)


# ---------------------------------------------------------------------------------------------
# the leak cases


def test_spoken_ssn_after_its_keyword() -> None:
    text = "my social security number is one two three, four five, six seven eight nine"

    assert _covered(text, "one two three, four five, six seven eight nine", PiiType.SSN)


@pytest.mark.parametrize(
    "text",
    [
        "my SSN is 123456789",
        "social is 123 45 67 89",
        "the security number, 234, 56, 7890",
    ],
)
def test_nine_digits_near_an_ssn_keyword_are_an_ssn(text: str) -> None:
    (span,) = _spans(text)

    assert (span.type, span.detector) == (PiiType.SSN, Detector.REGEX)


def test_invalid_nine_digits_near_an_ssn_keyword_are_still_masked() -> None:
    (span,) = _spans("my ssn is 000 12 3456")

    assert (span.type, span.detector) == (PiiType.SSN, Detector.CONTEXT)


def test_the_cvv_is_masked() -> None:
    text = "the CVV is four five six"

    assert _spans(text) == (Span(11, len(text), PiiType.NUMBER, Detector.CONTEXT),)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("the security code is 1234", "1234"),
        ("my PIN is four eight two one", "four eight two one"),
        ("cvc 987", "987"),
        ("the three digit CVV on the back, it's 321", "321"),
        ("my pin number's 0000", "0000"),
    ],
)
def test_short_codes_always_mask(text: str, fragment: str) -> None:
    assert _covered(text, fragment, PiiType.NUMBER)


def test_sort_code_spoken_with_zeros() -> None:
    text = "sort code twenty, oh oh, oh oh"

    assert _covered(text, "twenty, oh oh, oh oh", PiiType.NUMBER)


def test_sort_code_written() -> None:
    assert _covered("the sort code is 20-00-00", "20-00-00", PiiType.NUMBER)


def test_zip_code() -> None:
    assert _covered("zip code 10001", "10001", PiiType.NUMBER)
    assert _spans("zip 1000") == ()


def test_phone_dictated_with_got_it_between_groups() -> None:
    text = "my number is two one two, got it, five five five, got it, oh one four seven"

    (span,) = _all(text)
    assert (span.type, span.detector) == (PiiType.PHONE, Detector.REGEX)
    assert text[span.start : span.end] == (
        "two one two, got it, five five five, got it, oh one four seven"
    )


def test_phone_read_back_with_a_repeat() -> None:
    text = "phone? Two one two. Two one two, got it. Five five five. Oh one four seven"

    assert _covered(text, "Two one two. Two one two, got it. Five five five. Oh one four seven")


def test_card_read_back_in_groups_of_four() -> None:
    text = (
        "card number four one one one, noted, one one one one, noted, "
        "one one one one, next, one one one one"
    )

    (span,) = _spans(text)
    assert span.type is PiiType.CARD


def test_a_luhn_valid_read_back_in_other_groups_is_a_number_not_a_card() -> None:
    text = "card number 41111, done, 111, done, 11111, done, 111"

    (span,) = _spans(text)

    assert (span.type, text[span.start : span.end]) == (
        PiiType.NUMBER,
        "41111, done, 111, done, 11111, done, 111",
    )


def test_card_read_back_needs_groups_of_four() -> None:
    text = "card number 41111, done, 111, done, 111111, done, 11111"

    assert all(span.type is not PiiType.CARD for span in _spans(text))


def test_phone_right_before_a_booking_time() -> None:
    text = "call me on 212 555 0147 at 4 pm"

    assert _covered(text, "212 555 0147", PiiType.PHONE)
    assert not _touched(text, "4 pm")
    assert _spans(text) == ()


def test_keyword_inside_a_claimed_span_is_gone() -> None:
    text = "phone 1234567"
    claimed = (Span(0, 5, PiiType.NAME, Detector.PATTERN),)

    assert context_spans(text, claimed, detect_all(text).leftovers) == ()


def test_placeholders_are_not_keywords() -> None:
    assert _spans("[PHONE] 1234567") == ()


@pytest.mark.parametrize(
    "text",
    [
        "account 1234567",
        "acct #7654321",
        "member ID 99887766",
        "policy number 12345678",
        "reference 3141592",
        "my ref's 3141592",
        "routing 021000021",
        "the cell 5551234",
        "my landline is 5551234",
        "insurance 1234567",
        "extension 1234567",
        "ext. 1234567",
        "telephone 1234567",
        "the card's 1234567",
        "my accounts are 1234567",
        "mobile: 1234567",
        "IBAN 1234567",
        "expiry 1234567",
        "1234567 is my account",
    ],
)
def test_keywords(text: str) -> None:
    (span,) = _spans(text)

    assert span.type is PiiType.NUMBER


@pytest.mark.parametrize(
    "text",
    [
        "account 123456",
        "phonetic 1234567",
        "cards4u 1234567",
        "the cvv is far away from " + "word " * 12 + "4567",
        "account " + "word " * 16 + "1234567",
        "1234567 " + "word " * 9 + "account",
        "there were 1234567 people",
    ],
)
def test_no_keyword_or_too_few_digits(text: str) -> None:
    assert _spans(text) == ()


def test_clusters_join_across_fillers_but_not_claimed_spans() -> None:
    text = "account 1234, uh, 567"
    found = detect_all(text)

    assert len(context_spans(text, found.validated, found.leftovers)) == 1
    blocker = (Span(13, 17, PiiType.NAME, Detector.PATTERN),)
    assert context_spans(text, blocker, found.leftovers) == ()


def test_cluster_that_validates_takes_the_validated_kind() -> None:
    text = "phone 212 555, uh, 0147"

    spans = context_spans(text, (), (DigitRun(6, len(text), "2125550147"),))

    assert spans == (Span(6, len(text), PiiType.PHONE, Detector.REGEX),)


def test_validated_kind_wins_over_number_when_spans_overlap() -> None:
    text = "phone 212, 555, uh, 01, noted, 47"

    (span,) = _spans(text)

    assert (span.start, span.end, span.type) == (6, len(text), PiiType.PHONE)


def test_protected_argument_is_used() -> None:
    text = "account 1234567"
    found = detect_all(text)

    assert context_spans(text, found.validated, found.leftovers, protected_in(text)) == _spans(text)


# ---------------------------------------------------------------------------------------------
# what stays


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("my phone number is 212 555 0147, see you Tuesday at 4:30", "Tuesday at 4:30"),
        ("account number, March 5th 2027", "March 5th 2027"),
        ("my account number, between 2 and 4", "between 2 and 4"),
        ("the card was charged $1,250", "$1,250"),
        ("my account was twelve hundred pounds", "twelve hundred pounds"),
        ("account number please, an order of 3 items", "3"),
        ("phone me at 4:30 or 5:15 on the 5th of March", "4:30 or 5:15"),
        ("the pin is 4821, see you at 4 pm", "4 pm"),
    ],
)
def test_bookings_and_prices_near_keywords_stay(text: str, fragment: str) -> None:
    assert not _touched(text, fragment)


def test_context_module_is_pure() -> None:
    assert not (imported_roots(context) & PURE_FORBIDDEN)
