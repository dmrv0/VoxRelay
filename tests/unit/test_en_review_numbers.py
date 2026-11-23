"""English leak review: number leaks in the detection and context rules, each fixed test first.

Every value is fictional: the test cards `4111 ...` and `5555 5555 5555 4444`, `555-01xx`
numbers, the never-issued SSN `123-45-6789`, made-up codes and expiry dates.
"""

import pytest

from voxrelay.pii.lang.en.context import LONG_RUN_DIGITS, context_spans
from voxrelay.pii.lang.en.detect import detect_all, fillers_between
from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.lang.en.pieces import pieces_of
from voxrelay.pii.lang.en.temporal import protected_in
from voxrelay.pii.masker import mask_text, verify_masked
from voxrelay.pii.model import PiiType, Span
from voxrelay.pii.text import en_casefold

YEAR = 2027
MAX_LEFT_DIGITS = 2  # what a long run may leave: nothing but a booking hour


def _mask(text: str) -> str:
    masked = mask_text(text, (), pack=ENGLISH, reference_year=YEAR).text
    verify_masked(masked, YEAR, pack=ENGLISH)
    return masked


def _spans(text: str) -> tuple[Span, ...]:
    found = detect_all(text)
    context = context_spans(text, found.validated, found.leftovers, protected_in(text))
    return tuple(sorted([*found.validated, *context]))


def _covered(text: str, fragment: str, kind: PiiType | None = None) -> bool:
    start = text.index(fragment)
    end = start + len(fragment)
    return any(
        span.start <= start and end <= span.end and (kind is None or span.type is kind)
        for span in _spans(text)
    )


# ---------------------------------------------------------------------------------------------
# 1. back-channel words between dictated groups

BACK_CHANNELS = (
    "yep",
    "yup",
    "uh-huh",
    "uh huh",
    "mm-hmm",
    "mhm",
    "sure",
    "thanks",
    "thank you",
    "go on",
    "alright",
    "all right",
    "cool",
    "perfect",
    "great",
    "lovely",
    "cheers",
    "okay",
)


@pytest.mark.parametrize("word", BACK_CHANNELS)
def test_spoken_card_between_back_channels(word: str) -> None:
    text = (
        f"Sure. Four one one one, {word}, one one one one, {word}, one one one one, {word}, "
        "one one one one."
    )

    assert _mask(text) == "Sure. [CARD]."


@pytest.mark.parametrize("word", BACK_CHANNELS)
def test_written_card_between_back_channels(word: str) -> None:
    assert _mask(f"Sure. 4111, {word}, 1111, {word}, 1111, {word}, 1111.") == "Sure. [CARD]."


@pytest.mark.parametrize("word", BACK_CHANNELS)
def test_spoken_phone_between_back_channels(word: str) -> None:
    text = f"Sure. Two one two, {word}, five five five, {word}, oh one two three."

    assert _mask(text) == "Sure. [PHONE]."


@pytest.mark.parametrize(
    "text",
    [
        "one two three, yep, four five, yep, six seven eight nine",
        "one two three, four five, six seven eight nine",
        "Two one two. Okay, and then? Five five five. Okay. Oh one two three.",
        "Two one two. Uh-huh. Five five five. Uh-huh. Oh one two three.",
        "Social is one two three. Mm-hmm. Four five. Mm-hmm. Six seven eight nine.",
        "Card number four one one one. Yep. One one one one. Yep. One one one one. Yep. "
        "One one one one.",
    ],
)
def test_read_backs_without_a_keyword_nearby(text: str) -> None:
    masked = _mask(text)

    assert "nine" not in masked
    assert "three" not in masked
    assert "one one" not in masked.lower()


def test_back_channels_are_fillers() -> None:
    for word in BACK_CHANNELS:
        gap = f", {word}, "
        assert fillers_between(f"1{gap}2", 1, 1 + len(gap)), word


@pytest.mark.parametrize("gap", [" go ", " on ", " thank ", " all ", " go on go on go on "])
def test_only_whole_back_channel_phrases_are_fillers(gap: str) -> None:
    assert not fillers_between(f"1{gap}2", 1, 1 + len(gap))


def test_keyword_less_read_back_takes_the_validated_kind() -> None:
    card = "4111, yep, 1111, yep, 1111, yep, 1111"
    phone = "Two one two. Uh-huh. Five five five. Uh-huh. Oh one two three"
    ssn = "one two three, yep, four five, yep, six seven eight nine"

    assert _covered(card, card, PiiType.CARD)
    assert _covered(phone, phone, PiiType.PHONE)
    assert _covered(ssn, ssn, PiiType.SSN)


@pytest.mark.parametrize(
    "text",
    [
        # Luhn-valid, but not in groups of four: no keyword, no card (`done` is not a filler)
        "41111, done, 111, done, 11111, done, 111",
        # nine digits not in the 3-2-4 shape are not an SSN without a keyword
        "one two three four, yep, five, yep, six seven eight nine",
        # an invalid SSN area (000)
        "zero zero zero, yep, four five, yep, six seven eight nine",
        # booking hours and short numbers are never joined into a number
        "we can do 10, 11, 12, 13 or 14, okay, 15, okay, 16",
        "rooms 12, 34 and 56",
    ],
)
def test_keyword_less_read_backs_stay_bounded(text: str) -> None:
    # nine digits or more are still a plain `NUMBER` (over-mask), never a validated kind
    assert all(span.type is PiiType.NUMBER for span in _spans(text))
    assert sum(char.isdigit() for char in normalize_numbers(text).text) >= LONG_RUN_DIGITS or (
        _spans(text) == ()
    )


# ---------------------------------------------------------------------------------------------
# 2. card codes and expiry dates


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        (
            "Card's 4111 1111 1111 1111, the code on the back is 123",
            "Card's [CARD], the code on the back is [NUMBER]",
        ),
        (
            "and the three digits on the back are one two three.",
            "and the three digits on the back are [NUMBER].",
        ),
        (
            "Three digit code on the back is four five six",
            "Three digit code on the back is [NUMBER]",
        ),
        ("And the code on the back? Four five six.", "And the code on the back? [NUMBER]."),
        ("the four digits on the back are 1234", "the four digits on the back are [NUMBER]"),
        ("CSC 123", "CSC [NUMBER]"),
        ("the cvc is 321", "the cvc is [NUMBER]"),
        (
            "Card's 4111 1111 1111 1111, expires April 2028, security number 123",
            "Card's [CARD], expires [NUMBER], security number [NUMBER]",
        ),
        ("expires 04/28", "expires [NUMBER]"),
        ("Exp 04/28", "Exp [NUMBER]"),
        ("Exp. 4/2028", "Exp. [NUMBER]"),
        ("expiry oh four twenty-eight", "expiry [NUMBER]"),
        ("The expiry date is oh four slash two eight", "The expiry date is [NUMBER]"),
        ("It expires in April twenty-eight", "It expires in [NUMBER]"),
        (
            "Expiry is April twenty twenty-eight and security code seven three seven",
            "Expiry is [NUMBER] and security code [NUMBER]",
        ),
        ("the expiration date is April 2028", "the expiration date is [NUMBER]"),
        (
            "The card is 5555 5555 5555 4444 expires 04/28 CVV 123",
            "The card is [CARD] expires [NUMBER] CVV [NUMBER]",
        ),
        (
            "Long number on the front: 4111 1111 1111 1111, expiry oh four twenty-eight, and the "
            "three digits on the back are one two three.",
            "Long number on the front: [CARD], expiry [NUMBER], and the three digits on the back "
            "are [NUMBER].",
        ),
    ],
)
def test_card_codes_and_expiry_dates(text: str, masked: str) -> None:
    assert _mask(text) == masked


def test_security_number_with_nine_digits_is_still_an_ssn() -> None:
    text = "the security number, 234, 56, 7890"

    assert _covered(text, "234, 56, 7890", PiiType.SSN)


@pytest.mark.parametrize(
    "text",
    [
        "the offer expires on Tuesday at 4 pm",
        "my subscription expires next week, can we meet March 5th at 2:30",
        "it expires tomorrow",
        "expiry is fine, see you on the 5th at 3 pm",
    ],
)
def test_booking_dates_after_an_expiry_word_stay(text: str) -> None:
    assert _mask(text) == text


# ---------------------------------------------------------------------------------------------
# 3. phone cues and local numbers


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        (
            "Area code is two one two, and then five five five oh one two three",
            "Area code is [PHONE]",
        ),
        ("Area code 212, then 555 0123", "Area code [PHONE]"),
        ("Call me at 555 0123 tomorrow", "Call me at [NUMBER] tomorrow"),
        ("Text me on five five five, oh one two three", "Text me on [NUMBER]"),
        ("Reach me at five five five oh one two three", "Reach me at [NUMBER]"),
        ("you can reach me on 555 0123", "you can reach me on [NUMBER]"),
        ("ring me on five five five oh one two three", "ring me on [NUMBER]"),
        ("my callback is 555 0123", "my callback is [NUMBER]"),
    ],
)
def test_phone_cues(text: str, masked: str) -> None:
    assert _mask(text) == masked


def test_call_me_at_a_time_stays() -> None:
    text = "call me at 4 pm or text me on Tuesday at 10"

    assert _mask(text) == text


# ---------------------------------------------------------------------------------------------
# 4. partial numbers after `extension`, `ending` and `last four`


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("It's 212 555 0123 extension 4567.", "It's [PHONE] extension [NUMBER]."),
        ("ext. 123", "ext. [NUMBER]"),
        ("card ending in 4444", "card ending in [NUMBER]"),
        ("Account ending three four five six", "Account ending [NUMBER]"),
        ("Last four of my social are six seven eight nine", "Last four of my social are [NUMBER]"),
        ("The last four digits are one one one one", "The last four digits are [NUMBER]"),
        ("the last 4 are 1234", "the last 4 are [NUMBER]"),
    ],
)
def test_partial_numbers(text: str, masked: str) -> None:
    assert _mask(text) == masked


def test_partial_cue_needs_three_digits() -> None:
    assert _mask("ending in 12") == "ending in 12"


# ---------------------------------------------------------------------------------------------
# 5. a keyword's window does not swallow a year-first date


def test_year_first_date_after_a_clause_stays() -> None:
    text = "Policy number is ABC, and the meeting is on 2027 03 05 at 1400 hours"

    assert _mask(text) == text


@pytest.mark.parametrize("date", ["2027 03 05", "2027-03-05", "2027.3.5", "2027/12/31"])
def test_year_first_dates_are_not_pieces(date: str) -> None:
    text = f"account number please, the visit is {date}"
    found = detect_all(text)

    assert pieces_of(text, en_casefold(text), found.leftovers, found.validated) == []


@pytest.mark.parametrize("value", ["2027 13 05", "2027 03 32", "1234 03 05"])
def test_year_first_shape_needs_a_real_date(value: str) -> None:
    text = f"account number please, {value}"
    found = detect_all(text)

    assert pieces_of(text, en_casefold(text), found.leftovers, found.validated) != []


def test_year_first_date_right_after_a_keyword_is_the_number() -> None:
    assert _mask("my account number is 2027 03 05") == "my account number is [NUMBER]"


# ---------------------------------------------------------------------------------------------
# self-consistency: what `mask_text` leaves, the English residue check accepts


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("4111 1111 1111 1111 1111 1111 1111 12 pm", "[CARD] pm"),
        ("Tuesday 4111 1111 1111 1111 1111 1111 1111 11 pm", "Tuesday [CARD] pm"),
        ("thanks 1111 1111 four 11 am", "thanks [NUMBER] am"),
        ("2027 03/05/2027 four o'clock 07700 900123 11 pm", "[NUMBER] o'clock [PHONE] pm"),
    ],
)
def test_long_runs_glued_to_an_hour_are_masked(text: str, masked: str) -> None:
    assert _mask(text) == masked


@pytest.mark.parametrize(
    "text",
    [
        "call me at 4 pm",
        "1111 1111 at 4 pm",
        "1234567 4 pm",
        "1111 13 pm",
    ],
)
def test_short_runs_and_real_times_stay(text: str) -> None:
    assert _mask(text) == text


# ---------------------------------------------------------------------------------------------
# coordinator findings: long keyword-less runs, partial groups beside a placeholder


@pytest.mark.parametrize(
    "text",
    [
        "at four 1 2 3 4 5 6 7 8 pm",
        "1 2 3 4 5 6 7 8 9 pm",
        "it is one two three four five six seven eight nine",
        "the code was 987654321 I think",
        "ok 12 34 56 78 9",
    ],
)
def test_nine_unclaimed_digits_are_masked_without_a_keyword(text: str) -> None:
    masked = _mask(text)

    assert "[NUMBER]" in masked
    assert sum(char.isdigit() for char in masked) <= MAX_LEFT_DIGITS


@pytest.mark.parametrize(
    "text",
    ["there were 12345678 people", "call me at 4 pm on 03/05/2027", "it cost $1,250,000,000"],
)
def test_eight_digits_bookings_and_amounts_stay(text: str) -> None:
    assert _mask(text) == text


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("it is 212, 45 67, 123-45-6789 ok", "it is [PHONE] ok"),
        ("it is 0123, 4111 1111 1111 1111 45 67, 6789 ok", "it is [CARD] ok"),
        ("it is 212 555 0123-45-6789 1 ok", "it is [PHONE] ok"),
        ("it is 45-6789-212-555-0123 ok", "it is [PHONE] ok"),
        ("it is 67 4111-1111-1111-1111 45-6789 ok", "it is [CARD] ok"),
        ("it is 212 4567 212 555 0123 ok", "it is [PHONE] ok"),
    ],
)
def test_partial_groups_beside_a_validated_number_join_it(text: str, masked: str) -> None:
    assert _mask(text) == masked


def test_absorbed_groups_never_take_in_a_booking() -> None:
    text = "my number is 212 555 0147 and 4:30 works"

    assert _mask(text) == "my number is [PHONE] and 4:30 works"


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("212 555 0123 67 4:30 and", "[PHONE] 4:30 and"),
        ("call 67 212 555 0123 at 4:30", "call [PHONE] at 4:30"),
    ],
)
def test_only_the_free_edge_of_a_stretch_joins_and_the_booking_stays(
    text: str, masked: str
) -> None:
    assert _mask(text) == masked


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ("four 5555 5555 5555 4444 . one one one one 4:30 ok", "[CARD] 4:30 ok"),
        ("4111-1111-1111-1111 6789 0123 4:30 ok", "[CARD] 4:30 ok"),
        ("03/05/2027 thanks -45 07700 900123 ok", "03/05/2027 thanks -[PHONE] ok"),
    ],
)
def test_absorption_takes_the_rest_of_the_run_but_never_a_booking(text: str, masked: str) -> None:
    assert _mask(text) == masked
