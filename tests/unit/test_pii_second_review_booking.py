"""Task 4.5 (H5, M6, M7, M11, M12): booking dates, times and amounts survive; real PII still goes.

Synthetic strings only. A booking phrase that is masked is a defect, not "failing safe".
"""

import pytest
from hypothesis import given

from tests.pii_gen import booking_with_keyword
from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import deterministic_spans, mask_text, verify_masked
from voxrelay.pii.model import PiiType

CALL_YEAR = 2027  # the year of the recordings: dates in it are bookings, not birth dates


def _types(text: str) -> list[PiiType]:
    return [entity.type for entity in mask_text(text, pack=TURKISH).entities]


# ---------------------------------------------------------------------------------------------
# H5: addresses and birth dates must not swallow booking dates


@pytest.mark.parametrize(
    "text",
    [
        "Sokakta yürürken aradım, 5 Kasım saat 14:00 uygun mu?",
        "Bu cadde çok kalabalık, randevuyu 5 Kasım saat 15:00 a alalım",
        "Apartmandayım şu an, randevu 5 Kasım saat 14:00 olsun",
        "Mahallemizdeki şube için 5 Kasım saat 10:00",
        "doğum günüm için 5 Kasım saat 14:00 randevu",
        "Kızımın doğum günü 7 Kasım, o gün saat 15:00",
        "doğum günüm 3 Mayıs.",
        "doğum günü partisi için 05.03.2027 tarihinde randevu olsun",
    ],
)
def test_booking_dates_next_to_address_and_birthday_words_are_untouched(text: str) -> None:
    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert masked.text == text
    assert masked.entities == ()


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Gül Mahallesi Papatya Sokak No 5, 5 Kasım saat 14:00 uygun mu?", "5 Kasım saat 14:00"),
        ("papatya sokağı no 5 daire 3 Perşembe saat 10:00 olsun", "Perşembe saat 10:00"),
        ("Atatürk Bulvarı 12 numara, yarın 5 Kasım 16:00", "5 Kasım 16:00"),
        ("Gül Sokak No 5, 11 3 2027 saat 14", "11 3 2027 saat 14"),
        ("Gül Sokak No 5, on beş Kasım saat on dörtte", "on beş Kasım saat on dörtte"),
        ("Gül Sokak No 5, 05.03.2027 randevu", "05.03.2027 randevu"),
    ],
)
def test_real_addresses_are_masked_and_the_booking_after_them_stays(text: str, kept: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert "[ADDRESS]" in masked.text
    assert kept in masked.text
    for leaked in ("Papatya", "papatya", "Gül", "Atatürk", "Sokak", "sokağı", "Bulvarı"):
        assert leaked not in masked.text
    assert mask_text(masked.text, pack=TURKISH).text == masked.text
    verify_masked(masked.text, pack=TURKISH)


@pytest.mark.parametrize(
    "text",
    [
        "Sokağı kapattılar.",
        "Mahallesi güzel bir yer.",
        "Caddesi kapalı, yarın gelin.",
        "Sokak kapalı.",
    ],
)
def test_a_street_word_alone_is_not_an_address_when_nothing_names_it(text: str) -> None:
    assert mask_text(text, pack=TURKISH).text == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Doğum tarihim 15 03 1985.", "Doğum tarihim [DOB]."),
        ("15 Mart 1985'te doğdum.", "[DOB]'te doğdum."),
        (
            "15.03.1985 tarihinde doğdum, randevu 5 Kasım saat 14:00",
            "[DOB] tarihinde doğdum, randevu 5 Kasım saat 14:00",
        ),
        ("doğum tarihim 15 Mart 85", "doğum tarihim [DOB]"),
        ("Doğdum 3 Mayıs.", "Doğdum [DOB]."),
    ],
)
def test_birth_dates_in_turkish_orders_are_masked(text: str, expected: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == expected
    assert [e.type for e in masked.entities] == [PiiType.DOB]


def test_spoken_two_digit_year_birth_date_is_masked_whole() -> None:
    masked = mask_text("doğum tarihim on beş mart seksen beş", pack=TURKISH).text

    assert masked == "doğum tarihim [DOB]"


@given(booking_with_keyword())
def test_a_booking_phrase_near_any_keyword_family_stays_byte_identical(
    case: tuple[str, str],
) -> None:
    text, phrase = case

    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH).text

    assert phrase in masked
    assert mask_text(masked, reference_year=CALL_YEAR, pack=TURKISH).text == masked
    verify_masked(masked, CALL_YEAR, pack=TURKISH)


# ---------------------------------------------------------------------------------------------
# M6: times and day lists are not numbers


@pytest.mark.parametrize(
    "text",
    [
        "Numaranızı aldım. Perşembe 14.00, 15.00 ve 16.00 boş.",
        "telefon numaranız kayıtlı, 10, 11, 12, 13 Kasım uygun",
        "telefonda dediğim gibi 11 3 2027 saat 14",
        "kartınızı aldım, 10:00, 11:00, 12:00, 13:00 boş",
        "telefon numaranız tamam, saat 09.30 veya 10.30 olur, 11.30 da boş",
    ],
)
def test_times_day_lists_and_numeric_dates_near_a_keyword_are_untouched(text: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == text
    assert deterministic_spans(text, pack=TURKISH) == ()


def test_a_phone_next_to_a_time_still_goes_and_the_time_stays() -> None:
    masked = mask_text("telefonum 0532 123 45 67, randevu saat 14.30 olsun", pack=TURKISH).text

    assert masked == "telefonum [PHONE], randevu saat 14.30 olsun"


# ---------------------------------------------------------------------------------------------
# M7: amounts


@pytest.mark.parametrize(
    "text",
    [
        "kartımdan 12 bin 500 lira çekildi",
        "hesabımdan 3 bin 250 lira gitti",
        "hesabımdan 1250000 TL çekildi",
        "kartımdan 4 milyon 250 bin lira geçti",
        "kartımdan 12 bin 500 kuruş dolar euro avro tl gitti",
    ],
)
def test_amounts_near_a_keyword_are_untouched(text: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == text


def test_a_digit_group_followed_by_bin_is_one_value() -> None:
    assert normalize_numbers("12 bin 500").text == "12500"
    assert normalize_numbers("3 bin").text == "3000"
    assert normalize_numbers("4 milyon").text == "4000000"
    assert normalize_numbers("2 yüz").text == "200"
    assert normalize_numbers("on iki bin").text == "12000"


def test_an_account_number_next_to_an_amount_still_goes() -> None:
    masked = mask_text("hesabım 1234567890 ve 12 bin 500 lira", pack=TURKISH).text

    assert masked == "hesabım [NUMBER] ve 12 bin 500 lira"


# ---------------------------------------------------------------------------------------------
# M12: plates


@pytest.mark.parametrize(
    "text",
    [
        "25 TL 100 kuruş",
        "30 USD 250 gitti",
        "12 EUR 500 oldu",
        "40 GBP 300",
        "34 AB 123 numaralı",
    ],
)
def test_currency_codes_and_bare_two_letter_groups_are_not_plates(text: str) -> None:
    assert mask_text(text, pack=TURKISH).text == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("plakam 34 AB 123", "plakam [PLATE]"),
        ("34 ABC 123 plakalı araç", "[PLATE] plakalı araç"),
        ("araç 06 A 1234", "araç [PLATE]"),
    ],
)
def test_plates_with_a_keyword_or_three_letters_or_one_letter_are_masked(
    text: str, expected: str
) -> None:
    assert mask_text(text, pack=TURKISH).text == expected
