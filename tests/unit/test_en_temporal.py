"""English pack: booking dates and times as protected spans (`voxrelay.pii.lang.en.temporal`, pure).

Synthetic strings only (fictional `555-01xx` numbers, the test card `4111 ...`). A protected span
is where no fuzzy masking rule may emit anything, so a digit of a phone or card must never be in
one.
"""

import itertools

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.temporal import (
    BOOKING_PREFIXES,
    BOOKING_WORDS,
    is_booking_word,
    is_calendar_word,
    protected_in,
    protected_ranges,
    protected_spans,
    raw_spans,
)
from voxrelay.pii.model import Region


def _covers(text: str, fragment: str) -> bool:
    """True if `fragment` (its first occurrence in `text`) lies wholly inside one protected span."""
    start = text.index(fragment)
    end = start + len(fragment)
    return any(region.start <= start and end <= region.end for region in protected_in(text))


def _touches(text: str, fragment: str) -> bool:
    start = text.index(fragment)
    end = start + len(fragment)
    return any(region.start < end and start < region.end for region in protected_in(text))


def _pieces(text: str) -> list[str]:
    return [text[region.start : region.end] for region in protected_in(text)]


# ---------------------------------------------------------------------------------------------
# clock times


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("see you 4:30 then", "4:30"),
        ("see you 4.30 then", "4.30"),
        ("see you 16:45 then", "16:45"),
        ("see you 4:30 pm then", "4:30 pm"),
        ("see you 4:30pm then", "4:30pm"),
        ("it is 4 pm then", "4 pm"),
        ("it is 4pm then", "4pm"),
        ("it is 4 p.m. then", "4 p.m."),
        ("it is 4 PM then", "4 PM"),
        ("it is 11 a.m. then", "11 a.m."),
        ("it is four pm then", "four pm"),
        ("it is two thirty pm then", "two thirty pm"),
        ("it is four forty-five p.m. then", "four forty-five p.m."),
        ("it is nine oh five am then", "nine oh five am"),
        ("four o'clock is fine", "four o'clock"),
        ("four o\u2019clock is fine", "four o\u2019clock"),
        ("four o clock is fine", "four o clock"),
        ("twelve oclock is fine", "twelve oclock"),
        ("make it half past four", "half past four"),
        ("make it quarter to five", "quarter to five"),
        ("make it a quarter past two", "a quarter past two"),
        ("make it quarter after two", "quarter after two"),
        ("make it twenty past four", "twenty past four"),
        ("make it ten to five", "ten to five"),
        ("make it four in the afternoon", "four in the afternoon"),
        ("make it 7 in the morning", "7 in the morning"),
        ("see you at two thirty", "at two thirty"),
        ("see you at four fifteen", "at four fifteen"),
        ("see you at 2 30", "at 2 30"),
        ("see you at four", "at four"),
        ("see you at 14:00", "at 14:00"),
        ("see you by five", "by five"),
        ("see you around three", "around three"),
        ("see you after six", "after six"),
        ("see you at about four", "at about four"),
        ("see you Tuesday four fifteen", "Tuesday four fifteen"),
        ("see you tomorrow at two thirty", "tomorrow at two thirty"),
        ("see you at noon", "noon"),
        ("see you at midday", "midday"),
        ("see you at midnight", "midnight"),
        ("see you at lunchtime", "lunchtime"),
        ("see you in the morning", "in the morning"),
        ("see you this afternoon", "this afternoon"),
        ("see you early evening", "early evening"),
        ("see you tonight", "tonight"),
        ("see you at 4 I think", "at 4"),
    ],
)
def test_clock_times_are_protected(text: str, fragment: str) -> None:
    assert _covers(text, fragment)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("the code is two thirty", "two thirty"),
        ("the code is four fifteen", "four fifteen"),
        ("price 4.5 total", "4.5"),
        ("see you at 25", "25"),
        ("see you 13:75", "13:75"),
        ("see you 24:30", "24:30"),
        ("I am fine", "am"),
        ("good morning", "morning"),
        ("Oh, okay", "Oh"),
        ("twenty five", "twenty five"),
        ("it is 13 pm", "13"),
        ("version 1.2.300 ok", "2.300"),
    ],
)
def test_things_that_are_not_clock_times_are_not_protected(text: str, fragment: str) -> None:
    assert not _touches(text, fragment)


# ---------------------------------------------------------------------------------------------
# dates


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("how about Tuesday", "Tuesday"),
        ("how about next Tuesday", "next Tuesday"),
        ("how about this Friday", "this Friday"),
        ("how about Tuesday morning", "Tuesday morning"),
        ("how about Tuesdays", "Tuesdays"),
        ("how about Friday's slot", "Friday's"),
        ("how about March 5th", "March 5th"),
        ("how about march fifth", "march fifth"),
        ("how about March the twenty-first", "March the twenty-first"),
        ("how about March thirty-first", "March thirty-first"),
        ("how about the 5th of March", "the 5th of March"),
        ("how about the fifth of March", "the fifth of March"),
        ("how about 5th March", "5th March"),
        ("how about 5 March 2027", "5 March 2027"),
        ("how about 5 of March", "5 of March"),
        ("how about March 5, 2027", "March 5, 2027"),
        ("how about March 2027", "March 2027"),
        ("how about March twenty twenty seven", "March twenty twenty seven"),
        ("how about November", "November"),
        ("how about the fifth", "the fifth"),
        ("how about the 21st", "the 21st"),
        ("how about the twelfth", "the twelfth"),
        ("how about on the twentieth", "the twentieth"),
        ("how about in May", "in May"),
        ("how about May 5th", "May 5th"),
        ("how about May 5", "May 5"),
        ("how about May the fifth", "May the fifth"),
        ("how about the 5th of May", "the 5th of May"),
        ("how about May 2027", "May 2027"),
        ("how about early May", "early May"),
        ("how about mid-May", "mid-May"),
        ("how about 5/3", "5/3"),
        ("how about 03/05/2027", "03/05/2027"),
        ("how about 12/25/2027", "12/25/2027"),
        ("how about 5-3-2027", "5-3-2027"),
        ("how about 05.03.27", "05.03.27"),
        ("how about 03 05 2027", "03 05 2027"),
        ("how about tomorrow", "tomorrow"),
        ("how about today", "today"),
        ("how about tomorrow's slot", "tomorrow's"),
        ("how about next week", "next week"),
        ("how about this week", "this week"),
        ("how about next month", "next month"),
        ("how about this weekend", "this weekend"),
        ("how about the day after tomorrow", "the day after tomorrow"),
        ("how about the week after next", "the week after next"),
        ("how about tomorrow afternoon", "tomorrow afternoon"),
    ],
)
def test_dates_weekdays_and_relative_days_are_protected(text: str, fragment: str) -> None:
    assert _covers(text, fragment)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("you may call me", "may"),
        ("May I have your number", "May"),
        ("this may take a while", "may"),
        ("it may be fine", "may"),
        ("the 5 may come", "may"),
        ("the second one", "second"),
        ("a fifth of it", "fifth"),
        ("Marching on", "Marching"),
        ("weekday", "weekday"),
    ],
)
def test_other_words_are_not_protected(text: str, fragment: str) -> None:
    assert not _touches(text, fragment)


# ---------------------------------------------------------------------------------------------
# ranges, lists and durations


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("free between 2 and 4 then", "between 2 and 4"),
        ("free between two and four pm then", "between two and four pm"),
        ("free between 2:30 and 4 then", "between 2:30 and 4"),
        ("free 2 to 4 pm then", "2 to 4 pm"),
        ("free 2-4pm then", "2-4pm"),
        ("free two, three or four pm then", "two, three or four pm"),
        ("free from 2 to 4 then", "from 2 to 4"),
        ("free at two or three then", "at two or three"),
        ("free two or three o'clock then", "two or three o'clock"),
        ("free Monday, Tuesday or Wednesday then", "Monday, Tuesday or Wednesday"),
        ("free Monday and Tuesday at 4 pm then", "Monday and Tuesday at 4 pm"),
        ("free Tuesday at 4 pm then", "Tuesday at 4 pm"),
        ("free 4 pm on Tuesday then", "4 pm on Tuesday"),
        ("free in two days then", "in two days"),
        ("free two weeks then", "two weeks"),
        ("free 2 or 3 days then", "2 or 3 days"),
        ("free a week from now then", "a week from now"),
        ("free in a week then", "in a week"),
        ("free in a couple of days then", "in a couple of days"),
        ("free in 10 minutes then", "in 10 minutes"),
        ("free 3 days from today then", "3 days from today"),
    ],
)
def test_ranges_lists_and_durations_are_protected(text: str, fragment: str) -> None:
    assert _covers(text, fragment)


def test_a_bare_list_of_numbers_is_not_a_time() -> None:
    assert protected_in("two or three") == ()
    assert protected_in("pick 2, 3 or 4") == ()


# ---------------------------------------------------------------------------------------------
# leak guards


PHONE_SPOKEN = "two one two five five five oh one four seven"


@pytest.mark.parametrize(
    ("text", "number"),
    [
        (PHONE_SPOKEN, PHONE_SPOKEN),
        (f"my number is {PHONE_SPOKEN}", PHONE_SPOKEN),
        (f"call me at {PHONE_SPOKEN}", PHONE_SPOKEN),
        ("call me at 212 555 0147", "212 555 0147"),
        ("call me at 1 212 555 0147", "1 212 555 0147"),
        ("call me at 1-212-555-0147", "1-212-555-0147"),
        ("call me at two twelve, five five five, oh one four seven", "two twelve"),
        ("call me at two twelve five five five oh one four seven", "two twelve"),
        ("call me at oh seven seven double oh nine double oh one two three", "oh seven"),
        ("call me at 07700 900123", "07700 900123"),
        ("card 4111 1111 1111 1111", "4111 1111 1111 1111"),
        ("card four one one one one one one one one one one one", "four one one one"),
        ("number 555 03 05 2027 1234", "555 03 05 2027 1234"),
        ("number 555 03/05/2027", "555 03/05/2027"),
        ("number 03/05/2027 555", "03/05/2027 555"),
        ("number 1 5/3", "1 5/3"),
        ("number 555 0147 7 pm", "555 0147 7"),
        ("number five five five oh one four seven, seven pm", "four seven, seven"),
        ("number 555 0147 7 o'clock", "555 0147 7"),
        ("number 555 0147, 2 to 4", "555 0147, 2"),
        ("number 555 0147 2 weeks", "555 0147 2"),
        ("number 555 0147 7 in the morning", "555 0147 7"),
        ("number 555 0147 5 of May", "555 0147 5"),
        ("number 555 0147 5 May", "555 0147 5"),
        ("I live at 22 Baker Street", "22"),
        ("I am at 4 Main Road", "4"),
    ],
)
def test_no_digit_of_a_number_is_protected(text: str, number: str) -> None:
    assert not _touches(text, number)


@pytest.mark.parametrize(
    ("text", "phone"),
    [
        (f"may {PHONE_SPOKEN}", PHONE_SPOKEN),
        (f"March {PHONE_SPOKEN}", PHONE_SPOKEN),
        (f"March 5 {PHONE_SPOKEN}", f"5 {PHONE_SPOKEN}"),
        (f"half past {PHONE_SPOKEN}", PHONE_SPOKEN),
        (f"Tuesday {PHONE_SPOKEN}", PHONE_SPOKEN),
        (f"tomorrow at {PHONE_SPOKEN}", PHONE_SPOKEN),
        (f"tomorrow on {PHONE_SPOKEN}", PHONE_SPOKEN),
        (f"between {PHONE_SPOKEN}", PHONE_SPOKEN),
        (f"at about {PHONE_SPOKEN}", PHONE_SPOKEN),
        (f"in {PHONE_SPOKEN} days", PHONE_SPOKEN),
        (f"{PHONE_SPOKEN} pm", PHONE_SPOKEN),
        (f"{PHONE_SPOKEN} o'clock", PHONE_SPOKEN),
        (f"{PHONE_SPOKEN} or three pm", PHONE_SPOKEN),
        (f"{PHONE_SPOKEN} past two", PHONE_SPOKEN),
        (f"the {PHONE_SPOKEN}", PHONE_SPOKEN),
        ("from 2125550147 to 4", "2125550147"),
    ],
)
def test_a_booking_word_next_to_a_dictated_phone_protects_none_of_it(text: str, phone: str) -> None:
    assert not _touches(text, phone)


def test_an_at_time_before_a_capitalised_word_is_an_address_not_a_time() -> None:
    assert not _touches("deliver to me at 22 Baker Street", "22")
    assert _covers("see you at 4 PM", "at 4 PM")
    assert _covers("see you at 4 Tuesday", "at 4 Tuesday")


# ---------------------------------------------------------------------------------------------
# the shape of the result


def test_the_result_is_sorted_disjoint_and_inside_the_text() -> None:
    text = "March 5th at 2 pm, tomorrow at 4:30 or Tuesday at half past three"

    regions = protected_in(text)

    assert regions
    assert all(isinstance(region, Region) for region in regions)
    for first, second in itertools.pairwise(regions):
        assert first.end < second.start
    assert regions[0].start >= 0
    assert regions[-1].end <= len(text)


def test_neighbouring_expressions_are_merged() -> None:
    assert _pieces("ok next Tuesday at 4 pm then") == ["next Tuesday at 4 pm"]
    assert _pieces("ok March 5th, 2 pm then") == ["March 5th, 2 pm"]


def test_spans_are_in_raw_offsets_through_number_words_and_zero_width_characters() -> None:
    text = "March twenty-fifth\u200b at four thirty"

    (region,) = protected_in(text)

    assert text[region.start : region.end] == text


def test_protected_spans_takes_the_normalized_copy_of_the_same_text() -> None:
    text = "tomorrow at 4"

    assert protected_spans(text, normalize_numbers(text)) == protected_in(text)
    with pytest.raises(ValueError, match="same text"):
        protected_spans("another", normalize_numbers(text))


def test_raw_spans_maps_the_normalized_ranges() -> None:
    text = "the fifteenth of March is fine"
    norm = normalize_numbers(text)

    assert raw_spans(norm, protected_ranges(norm)) == protected_spans(text, norm)


def test_no_expression_no_span() -> None:
    assert protected_in("hello how are you") == ()
    assert protected_in("") == ()


def test_a_long_text_is_linear() -> None:
    text = "at four, " * 5000 + "five " * 5000

    assert len(protected_in(text)) == 1


# ---------------------------------------------------------------------------------------------
# helper words


def test_booking_words_are_the_calendar_and_booking_words() -> None:
    assert {"march", "tuesday", "tomorrow", "today", "tonight", "noon"} <= BOOKING_WORDS
    assert "may" not in BOOKING_WORDS  # a modal verb far more often than a month
    assert BOOKING_PREFIXES == ("appointment", "booking", "reservation")


@pytest.mark.parametrize(
    "word", ["Tuesday,", "MARCH", "tomorrow's", "appointments", "Booking", "noon.", "Friday\u2019s"]
)
def test_booking_words_are_recognised_with_case_punctuation_and_possessives(word: str) -> None:
    assert is_booking_word(word)


@pytest.mark.parametrize("word", ["may", "john", "gmail", "", "...", "marching"])
def test_other_words_are_not_booking_words(word: str) -> None:
    assert not is_booking_word(word)


def test_is_calendar_word_takes_months_and_weekdays_only() -> None:
    assert is_calendar_word("May")
    assert is_calendar_word("june")
    assert is_calendar_word("Tuesday's")
    assert is_calendar_word("Fridays")
    assert not is_calendar_word("tomorrow")
    assert not is_calendar_word("noon")
    assert not is_calendar_word("mayday")
    assert not is_calendar_word("")


# ---------------------------------------------------------------------------------------------
# properties

_HOURS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]
_MINUTES = ["", " fifteen", " thirty", " forty-five", " oh five", " twenty"]
_AMPM = ["", " pm", " a.m.", " PM"]
_DAYS = ["Monday", "Tuesday", "next Friday", "this Thursday", "tomorrow", "today"]
_MONTHS = ["January", "March", "June", "September", "December"]
_ORDINALS = ["first", "second", "fifth", "twelfth", "twenty-third", "thirty-first", "5th", "22nd"]


@st.composite
def _booking_phrase(draw: st.DrawFn) -> str:
    hour = draw(st.sampled_from(_HOURS))
    kind = draw(st.integers(0, 5))
    if kind == 0:
        day = draw(st.sampled_from(_DAYS))
        at = draw(st.sampled_from([" at ", " "]))
        return f"{day}{at}{hour}{draw(st.sampled_from(_MINUTES))}{draw(st.sampled_from(_AMPM))}"
    if kind == 1:
        return f"at {hour}{draw(st.sampled_from(_MINUTES))}{draw(st.sampled_from(_AMPM))}"
    if kind == 2:  # noqa: PLR2004
        lead = draw(st.sampled_from(["half past", "quarter to", "a quarter past"]))
        return f"{lead} {hour}"
    if kind == 3:  # noqa: PLR2004
        return f"{draw(st.sampled_from(_MONTHS))} {draw(st.sampled_from(_ORDINALS))}"
    if kind == 4:  # noqa: PLR2004
        return f"the {draw(st.sampled_from(_ORDINALS))} of {draw(st.sampled_from(_MONTHS))}"
    return f"{hour}{draw(st.sampled_from(_MINUTES))} {draw(st.sampled_from(['pm', 'am']))}"


@given(_booking_phrase())
def test_generated_booking_phrases_are_fully_protected(phrase: str) -> None:
    text = f"so let's say {phrase} then"

    assert _covers(text, phrase), phrase


_UNIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


@st.composite
def _number(draw: st.DrawFn) -> str:
    """A phone or card number, spoken digit by digit or written in groups."""
    first = draw(st.sampled_from(["2125550", "07700900", "4111111111111", "1800555", "44207946"]))
    rest = draw(st.text(alphabet="0123456789", min_size=3, max_size=4))
    digits = first + rest
    if draw(st.booleans()):
        sizes = draw(st.lists(st.integers(2, 4), min_size=1, max_size=8))
        groups, index = [], 0
        for size in itertools.cycle(sizes):
            if index >= len(digits):
                break
            groups.append(digits[index : index + size])
            index += size
        return draw(st.sampled_from([" ", "-", ", "])).join(groups)
    words = []
    index = 0
    while index < len(digits):
        if digits[index : index + 2] == digits[index] * 2 and draw(st.booleans()):
            words.append(f"double {_UNIT_WORDS[int(digits[index])]}")
            index += 2
            continue
        zero = draw(st.sampled_from(["zero", "oh", "o"])) if index else "zero"
        words.append(zero if digits[index] == "0" else _UNIT_WORDS[int(digits[index])])
        index += 1
    return " ".join(words)


_BEFORE = [
    "call me at",
    "my number is",
    "Tuesday",
    "tomorrow at",
    "at",
    "at about",
    "it's",
    "May",
    "March",
    "half past",
    "between",
    "in",
    "the",
    "after",
    "Tuesday, 4 pm,",
]
_AFTER = ["", " thanks", " pm", " o'clock", " days", " or", ", okay", " in the morning", " to 4"]


@given(_number(), st.sampled_from(_BEFORE), st.sampled_from(_AFTER))
def test_generated_phone_and_card_dictations_never_overlap_a_protected_span(
    number: str, before: str, after: str
) -> None:
    text = f"so {before} {number}{after}"

    assert not _touches(text, number), text
