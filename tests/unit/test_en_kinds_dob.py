"""English birth dates: explicit cues any date, `birthday` only with a year before the call's.

Mirrors the Turkish `doğum günü` rule (`test_pii_birthday_year.py`). Synthetic strings only.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.unit.test_en_kinds import masked
from voxrelay.pii.lang.en.kinds import kind_spans
from voxrelay.pii.lang.en.temporal import protected_in
from voxrelay.pii.model import Detector, PiiType, Span

YEAR = 2027


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("DOB 03/05/1985", "DOB [DOB]"),
        ("date of birth: 15/03/1985", "date of birth: [DOB]"),
        ("Date of birth 03-15-1985.", "Date of birth [DOB]."),
        ("D O B oh three oh five nineteen eighty five", "D O B [DOB]"),
        ("D.O.B. 3-5-85", "D.O.B. [DOB]"),
        ("dob15 3 1985", "dob[DOB]"),
        ("I was born on March 15th 1985", "I was born on [DOB]"),
        ("I was born in 1985", "I was born in [DOB]"),
        ("I was born March 15th", "I was born [DOB]"),
        ("she was born on the 15th of March 1985", "she was born on [DOB]"),
        ("birth date March 1985", "birth date [DOB]"),
        ("my birthdate is fifteenth of March nineteen eighty five", "my birthdate is [DOB]"),
        ("date of birth March the fifth, nineteen eighty-five", "date of birth [DOB]"),
        ("I was born twenty first of June twenty oh five", "I was born [DOB]"),
        ("date of birth is uh 5 Mar. 1985", "date of birth is uh [DOB]"),
        ("my date of birth is the fifth of March", "my date of birth is [DOB]"),
    ],
)
def test_a_date_after_an_explicit_cue_is_a_birth_date(text: str, expected: str) -> None:
    assert masked(text) == expected


def test_the_explicit_cue_wins_over_a_protected_booking_span() -> None:
    text = "I was born on March 15th"

    assert protected_in(text)
    assert masked(text) == "I was born on [DOB]"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "date of birth 15/03/1985, appointment March 5th 2027",
            "date of birth [DOB], appointment March 5th 2027",
        ),
        (
            "date of birth 15/03/1985, and March 5th works",
            "date of birth [DOB], and March 5th works",
        ),
    ],
)
def test_one_date_per_cue(text: str, expected: str) -> None:
    assert masked(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "I was born here, so March 5th works",
        "date of birth. Next Tuesday, 5 March 2027",
        "I was born on a Tuesday",
        "my date of birth is on the form",
    ],
)
def test_no_birth_date_without_a_date_right_after_the_cue(text: str) -> None:
    assert masked(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("my birthday is 5 March 1985", "my birthday is [DOB]"),
        ("my birthday is 5/3/85", "my birthday is [DOB]"),
        ("my birthday's March 5th, 1985", "my birthday's [DOB]"),
        ("birthdays: 15 3 1985", "birthdays: [DOB]"),
        ("my birthday is the fifth of March nineteen eighty five", "my birthday is [DOB]"),
    ],
)
def test_a_year_before_the_call_makes_a_birthday_a_birth_date(text: str, expected: str) -> None:
    assert masked(text, year=YEAR) == expected


@pytest.mark.parametrize(
    "text",
    [
        "my birthday is March 5th",
        "birthday party on 5 March 2027",
        "my birthday is 5/3/27",
        "birthday on 5 March 2028 please",
        "my birthday is 5/3/198",
        "birthday in 1985",
    ],
)
def test_no_year_the_call_year_or_later_after_birthday_is_a_booking(text: str) -> None:
    assert masked(text, year=YEAR) == text


def test_the_reference_year_decides() -> None:
    text = "birthday on 18/03/2027 please"

    assert masked(text, year=2027) == text
    assert masked(text, year=2028) == "birthday on [DOB] please"
    assert masked(text, year=2025) == text


def test_a_two_digit_year_is_the_century_that_is_not_after_the_call() -> None:
    assert masked("birthday 5/3/26", year=YEAR) == "birthday [DOB]"
    assert masked("birthday 5/3/28", year=YEAR) == "birthday [DOB]"  # 1928
    assert masked("birthday 5/3/27", year=YEAR) == "birthday 5/3/27"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("my birthday is 5 March 2026", "my birthday is [DOB]"),
        ("my birthday is 5 March 2030", "my birthday is [DOB]"),
        ("my birthday is 5/3/27", "my birthday is [DOB]"),
        ("my birthday is March 5th", "my birthday is March 5th"),
    ],
)
def test_without_a_reference_year_any_explicit_year_after_birthday_counts(
    text: str, expected: str
) -> None:
    assert masked(text, year=None) == expected


@pytest.mark.parametrize("year", [None, YEAR])
def test_explicit_cues_do_not_depend_on_the_year(year: int | None) -> None:
    assert masked("date of birth 5 March", year=year) == "date of birth [DOB]"
    assert masked("DOB 05/03/2027", year=year) == "DOB [DOB]"


def test_a_birth_date_is_cut_around_a_taken_span() -> None:
    text = "DOB 03/05/1985"
    taken = (Span(10, 14, PiiType.NUMBER, Detector.CONTEXT),)

    (span,) = kind_spans(text, taken, YEAR)

    assert (span.start, span.end, span.type, span.detector) == (
        4,
        9,
        PiiType.DOB,
        Detector.CONTEXT,
    )


def test_a_birth_date_wholly_taken_leaves_no_span() -> None:
    taken = (Span(4, 14, PiiType.NUMBER, Detector.CONTEXT),)

    assert kind_spans("DOB 03/05/1985", taken, YEAR) == ()


_CUES = ("my birthday is", "Birthday", "birthday on")
_SHAPES = ("{d}/{m}/{y}", "{d} {mn} {y}", "{mn} {d}, {y}", "the {d}th of {mn} {y}")
_MONTH_NAMES = ("January", "March", "May", "November", "December")


@st.composite
def _dated(draw: st.DrawFn) -> tuple[str, int]:
    day, month = draw(st.integers(4, 28)), draw(st.integers(1, 12))
    year = draw(st.integers(1930, 2035))
    shape = draw(st.sampled_from(_SHAPES))
    name = draw(st.sampled_from(_MONTH_NAMES))
    return shape.format(d=day, m=f"{month:02d}", y=year, mn=name), year


@given(_dated(), st.sampled_from(_CUES))
def test_a_dated_phrase_after_birthday_follows_the_year_rule(
    dated: tuple[str, int], cue: str
) -> None:
    date, year = dated
    text = f"{cue} {date} please"

    assert masked(text, year=YEAR) == (f"{cue} [DOB] please" if year < YEAR else text)
