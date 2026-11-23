"""Task 4.5 (H5): a date after `doğum günü` is a birth date when its year is before
the year of the call; with no year, or the call's year or a later one, it is a booking.

The reference year is passed in (the recording's `recorded_at`, in Europe/Istanbul); nothing here
reads the clock. With no reference year every explicit year after a birth cue is a birth date.
Synthetic strings only.
"""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.pii_gen import BOOKING_PHRASES, KEYWORD_SENTENCES
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import (
    deterministic_spans,
    mask_text,
    reference_year,
    verify_masked,
)
from voxrelay.pii.model import PiiType

YEAR = 2027
NEW_YEAR = 2028


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("doğum günüm 15.03.1985", "doğum günüm [DOB]"),
        ("Doğum günüm 15 Mart 1985, teşekkürler", "Doğum günüm [DOB], teşekkürler"),
        ("doğum günüm 15 mart 85", "doğum günüm [DOB]"),
        ("doğum günüm 15.03.85 idi", "doğum günüm [DOB] idi"),
        ("doğum günüm 15 03 1985", "doğum günüm [DOB]"),
        ("doğum günüm 3 Mayıs 2025", "doğum günüm [DOB]"),
        ("doğum günü partisi için 15.03.1990 tarihi", "doğum günü partisi için [DOB] tarihi"),
    ],
)
def test_a_year_before_the_call_makes_the_date_a_birth_date(text: str, expected: str) -> None:
    masked = mask_text(text, reference_year=YEAR, pack=TURKISH)

    assert masked.text == expected
    assert [e.type for e in masked.entities] == [PiiType.DOB]


@pytest.mark.parametrize(
    "text",
    [
        "doğum günüm 3 Mayıs.",
        "doğum günü 7 Kasım, o gün saat 15:00",
        "doğum günü partisi için 05.03.2027 tarihinde randevu olsun",
        "doğum günüm 11 Mart 2027 olsun",
        "doğum günüm 5 Kasım 2028 olsun",
        "doğum günüm 11.03.27",
        "doğum günü 11 Mart 2027 saat 14:00",
        "doğum günü için 18.03.2027 saat 10.30 uygun mu?",
        "doğum günü 11 3 2027 saat 14",
    ],
)
def test_no_year_the_call_year_or_a_later_year_is_a_booking(text: str) -> None:
    masked = mask_text(text, reference_year=YEAR, pack=TURKISH)

    assert masked.text == text
    assert masked.entities == ()


def test_the_reference_year_decides() -> None:
    text = "doğum günü 18.03.2027 olsun"

    assert mask_text(text, reference_year=2027, pack=TURKISH).text == text
    assert mask_text(text, reference_year=2028, pack=TURKISH).text == "doğum günü [DOB] olsun"
    assert mask_text(text, reference_year=2025, pack=TURKISH).text == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("doğum günüm 15.03.1985", "doğum günüm [DOB]"),
        ("doğum günü 05.03.2027 randevu", "doğum günü [DOB] randevu"),
        ("doğum günüm 3 Mayıs.", "doğum günüm 3 Mayıs."),
        ("doğum günü 7 Kasım, saat 15:00", "doğum günü 7 Kasım, saat 15:00"),
    ],
)
def test_without_a_reference_year_any_explicit_year_is_a_birth_date(
    text: str, expected: str
) -> None:
    assert mask_text(text, pack=TURKISH).text == expected


@pytest.mark.parametrize("year", [None, YEAR])
def test_birth_tarih_and_dogdum_cues_do_not_depend_on_the_year(year: int | None) -> None:
    assert (
        mask_text("doğum tarihim 5 Kasım", reference_year=year, pack=TURKISH).text
        == "doğum tarihim [DOB]"
    )
    assert mask_text("Doğdum 05.03.2027", reference_year=year, pack=TURKISH).text == "Doğdum [DOB]"


def test_deterministic_spans_and_verify_use_the_same_year() -> None:
    text = "doğum günü 18.03.2027 olsun"

    assert deterministic_spans(text, YEAR, pack=TURKISH) == ()
    assert len(deterministic_spans(text, 2028, pack=TURKISH)) == 1
    verify_masked(text, YEAR, pack=TURKISH)
    verify_masked(mask_text(text, reference_year=2028, pack=TURKISH).text, 2028, pack=TURKISH)


def test_reference_year_is_the_istanbul_year_of_the_recording() -> None:
    assert reference_year(datetime(2027, 3, 5, 8, 55, tzinfo=UTC)) == YEAR
    assert (
        reference_year(datetime(2027, 12, 31, 22, 30, tzinfo=UTC)) == YEAR + 1
    )  # 01:30 in Istanbul
    assert (
        reference_year(datetime(2028, 1, 1, 1, 0, tzinfo=timezone(timedelta(hours=3)))) == NEW_YEAR
    )
    assert (
        reference_year(datetime(2028, 1, 1, 1, 0, tzinfo=timezone(timedelta(hours=-5)))) == NEW_YEAR
    )


def test_reference_year_refuses_a_naive_time() -> None:
    with pytest.raises(ValueError, match="timezone"):
        reference_year(datetime(2027, 3, 5, 8, 55))


_BIRTH_CUES = ("doğum günüm", "Doğum günü", "doğum günümüz için")
_DATE_SHAPES = ("{d}.{m}.{y}", "{d} {mn} {y}", "{d}/{m}/{y}")
_MONTH_NAMES = ("Ocak", "Mart", "Mayıs", "Kasım", "Aralık")


@st.composite
def _dated(draw: st.DrawFn) -> tuple[str, int]:
    day, month = draw(st.integers(1, 28)), draw(st.integers(1, 12))
    year = draw(st.integers(1930, 2035))
    shape = draw(st.sampled_from(_DATE_SHAPES))
    name = draw(st.sampled_from(_MONTH_NAMES))
    return shape.format(d=day, m=f"{month:02d}", y=year, mn=name), year


@given(_dated(), st.sampled_from(_BIRTH_CUES))
def test_a_dated_phrase_after_a_birthday_cue_follows_the_year_rule(
    dated: tuple[str, int], cue: str
) -> None:
    date, year = dated
    text = f"{cue} {date} olsun"

    masked = mask_text(text, reference_year=YEAR, pack=TURKISH).text

    assert masked == (f"{cue} [DOB] olsun" if year < YEAR else text)
    assert mask_text(masked, reference_year=YEAR, pack=TURKISH).text == masked
    verify_masked(masked, YEAR, pack=TURKISH)


@given(
    st.sampled_from(BOOKING_PHRASES),
    st.sampled_from(KEYWORD_SENTENCES),
    st.sampled_from(("11 Mart 2027", "18.03.2027", "19 Mart 2027", "5.1.2028", "1 Ocak 2030")),
    st.booleans(),
)
def test_a_booking_date_with_the_call_year_or_later_stays_next_to_any_keyword(
    phrase: str, sentence: str, dated: str, dated_first: bool
) -> None:
    booking = f"Randevu {dated} saat 14:00 olsun, {phrase}"
    text = f"{booking} {sentence}" if dated_first else f"{sentence} {booking}"

    masked = mask_text(text, reference_year=YEAR, pack=TURKISH).text

    assert booking in masked
    verify_masked(masked, YEAR, pack=TURKISH)
