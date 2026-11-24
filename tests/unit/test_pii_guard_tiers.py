"""Task 4.7: the two-tier guard and the last masker fixes (synthetic strings only).

Anchored booking spans (`saat ...`, dates, weekdays, `HH:MM`) block every fuzzy rule; a bare
suffixed hour (`12'de`, `on dörtte`) protects only when no digit group stands right before it, so
a valid number whose last group is an hour with a suffix (`0532 212 34 12'den`) stays masked.
"""

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.pii_gen import tckn_digits, tr_iban_digits
from tests.pii_temporal_gen import (
    KEYWORD_FAMILIES,
    SuffixedNumber,
    booking_phrase,
    luhn_digits,
    suffixed_number,
)
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.lang.tr.residual import has_number_residue
from voxrelay.pii.masker import MASKER_VERSION, MaskIncomplete, mask_text, verify_masked
from voxrelay.pii.model import PiiType

YEAR = 2027


def _mask(text: str) -> str:
    return mask_text(text, reference_year=YEAR, pack=TURKISH).text


def _same(text: str) -> None:
    masked = mask_text(text, reference_year=YEAR, pack=TURKISH)
    assert masked.text == text
    assert masked.entities == ()
    verify_masked(text, YEAR, pack=TURKISH)


def _stable(text: str) -> None:
    assert _mask(text) == text
    verify_masked(text, YEAR, pack=TURKISH)


def test_the_masker_version_is_7() -> None:
    assert MASKER_VERSION == 7  # noqa: PLR2004


# ---------------------------------------------------------------------------------------------
# HIGH: a valid number whose last group is a suffixed hour


def _tckn_ending_in_an_hour() -> str:
    for first in range(100000000, 100000400):
        nine = str(first)
        digits = [int(char) for char in nine]
        tenth = (sum(digits[0:9:2]) * 7 - sum(digits[1:8:2])) % 10
        ten = [*digits, tenth]
        full = "".join(map(str, [*ten, sum(ten) % 10]))
        if int(full[-2:]) <= 23:  # noqa: PLR2004
            return full
    raise AssertionError("no TCKN found")  # pragma: no cover


def _card_ending_in_an_hour() -> str:
    for prefix in range(4111111111111100, 4111111111111200):
        card = luhn_digits(str(prefix)[:15])
        if int(card[-2:]) <= 23:  # noqa: PLR2004
            return card
    raise AssertionError("no card found")  # pragma: no cover


def _iban_ending_in_an_hour() -> str:
    bban = "0006100519786457841312"
    check = 98 - int(bban + "292700") % 97
    return f"TR{check:02d}{bban}"


def _groups(digits: str, size: int) -> str:
    return " ".join(digits[i : i + size] for i in range(0, len(digits), size))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Beni 0532 212 34 12'den arayın.", "Beni [PHONE]'den arayın."),
        ("0532 212 34 12'ye mesaj atın", "[PHONE]'ye mesaj atın"),
        ("0216 345 67 08'den arıyorum", "[PHONE]'den arıyorum"),
        ("Bu numaraya mesaj atın, 0532 212 34 12'ye.", "Bu numaraya mesaj atın, [PHONE]'ye."),
        (
            "sıfır beş yüz otuz iki, iki yüz on iki, otuz dört, on ikiden arıyorum",
            "[PHONE]den arıyorum",
        ),
        (
            "telefonum sıfır beş yüz otuz iki, iki yüz on iki, otuz dört, kırk dörtten",
            "telefonum [PHONE]ten",
        ),
        (f"{_groups(_tckn_ending_in_an_hour(), 3)}'e kayıtlı", "[TCKN]'e kayıtlı"),
        (f"TC {_tckn_ending_in_an_hour()}'den", "TC [TCKN]'den"),
        (f"{_groups(_card_ending_in_an_hour(), 2)}'den çekin", "[CARD]'den çekin"),
        (f"{_groups(_iban_ending_in_an_hour(), 4)}'ye gönderin", "[IBAN]'ye gönderin"),
    ],
)
def test_a_valid_number_whose_last_group_is_a_suffixed_hour_is_masked(
    text: str, expected: str
) -> None:
    assert _mask(text) == expected
    _stable(expected)


def test_a_suffixed_hour_after_a_digit_group_is_not_protected_but_alone_it_is() -> None:
    _same("Randevu 14'te olsun")
    _same("Randevu on dörtte olsun")
    _same("Yarın 14'te, 15'te ya da 16'da")
    _same("5 Kasım 14'te gelin")
    _same("05.03.2027 14'te gelin")
    _same("kart için 12'de, 14'te")


def test_a_run_of_nine_digits_ending_in_a_suffixed_hour_trips_the_residual_signal() -> None:
    # no validator accepts these: only the independent signal can see them
    for text in (
        "212 345 678 12'den arayın",
        "iki yüz on iki, üç yüz kırk beş, altı yüz yetmiş sekiz, on ikiden",
        "9 8 7 6 5 4 3 2 1 10'da",
    ):
        assert has_number_residue(text)
        with pytest.raises(MaskIncomplete):
            verify_masked(text, YEAR, pack=TURKISH)


def test_the_residual_signal_ignores_short_runs_protected_runs_and_a_masked_number() -> None:
    for text in (
        "Randevu 14'te olsun",
        "212 34 12'den",
        "5 Kasım 14'te gelin",
        "05.03.2027 14'te gelin",
        "saat 14 15 16 17 18 12'de",
        "12'den",
        "212 345 678 12 olsun",
        "Beni [PHONE]'den arayın",
        "212 345 678 12 ya da 14'te",
    ):
        assert not has_number_residue(text), text
        verify_masked(text, YEAR, pack=TURKISH)


@given(
    suffixed_number(),
    st.sampled_from((None, "before", "after")),
    booking_phrase(),
    st.sampled_from(KEYWORD_FAMILIES),
)
def test_a_valid_number_with_a_suffixed_last_group_is_masked_as_its_own_type(
    case: SuffixedNumber, side: str | None, phrase: str, keyword: str
) -> None:
    booking = f"Randevu {phrase} olsun."
    head = f"{booking} " if side == "before" else ""
    tail = f" {booking}" if side == "after" else ""
    text = f"{head}{keyword} {case.lead}{case.body}{case.suffix}.{tail}"

    masked = mask_text(text, reference_year=YEAR, pack=TURKISH).text

    prefix = f"{head}{keyword} {case.lead}"
    assert masked.startswith(prefix)
    found = re.fullmatch(r"\[(\w+)\]" + re.escape(f"{case.suffix}.{tail}"), masked[len(prefix) :])
    assert found is not None
    assert PiiType(found.group(1)) in case.types
    verify_masked(masked, YEAR, pack=TURKISH)


# ---------------------------------------------------------------------------------------------
# 2. DOB eats the next booking date


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Doğum tarihim 15 Mart 1990, randevuyu 5 Kasım'a alalım",
            "Doğum tarihim [DOB], randevuyu 5 Kasım'a alalım",
        ),
        (
            "Doğum tarihim 15.03.1990. Randevu 6 Kasım saat 10",
            "Doğum tarihim [DOB]. Randevu 6 Kasım saat 10",
        ),
        (
            "Doğum tarihim 15.03.1990, 6 Kasımda gelirim",
            "Doğum tarihim [DOB], 6 Kasımda gelirim",
        ),
        ("Doğum tarihim 15 Mart 1990 randevu 6 Kasım", "Doğum tarihim [DOB] randevu 6 Kasım"),
        ("Doğdum 15 Mart 1990 yarın 6 Kasım", "Doğdum [DOB] yarın 6 Kasım"),
    ],
)
def test_one_birth_date_per_cue_and_the_booking_date_after_it_stays(
    text: str, expected: str
) -> None:
    assert _mask(text) == expected
    _stable(expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12 Mart 1985 doğumluyum", "[DOB] doğumluyum"),
        ("Doğum günüm 15 Mart, 1990", "Doğum günüm [DOB]"),
        ("Doğum tarihim 15 Mart, 1990", "Doğum tarihim [DOB]"),
        ("Doğumluyum 12 Mart 1985", "Doğumluyum [DOB]"),
    ],
)
def test_dogumlu_is_a_cue_and_a_comma_may_stand_before_the_year(text: str, expected: str) -> None:
    assert _mask(text) == expected


def test_a_comma_never_makes_an_hour_the_year() -> None:
    _same("Doğum tarihim 5 Kasım, 14'te gelirim".replace("Doğum tarihim", "Randevu"))
    assert _mask("Doğum günüm 5 Kasım, 14'te") == "Doğum günüm 5 Kasım, 14'te"


# ---------------------------------------------------------------------------------------------
# 3. e-mail local parts made of calendar words


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Mail adresim nisan at gmail nokta com", "Mail adresim [EMAIL]"),
        ("nisan yılmaz at gmail nokta com", "[EMAIL]"),
        ("ekim kaya at hotmail nokta com", "[EMAIL]"),
        ("cuma 1990 at gmail nokta com", "[EMAIL]"),
        ("ali 5 kasım at gmail nokta com", "[EMAIL]"),
        ("nisan kaya@gmail.com", "[EMAIL]"),
        ("Mail adresim nisan 1990 et işareti gmail nokta com", "Mail adresim [EMAIL]"),
    ],
)
def test_with_a_strong_marker_the_walk_crosses_calendar_words(text: str, expected: str) -> None:
    assert _mask(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("randevu 5 Kasım ali at gmail nokta com", "randevu 5 Kasım [EMAIL]"),
        ("randevu 5 Kasım ali@gmail.com", "randevu 5 Kasım [EMAIL]"),
        ("randevu yarın ali at gmail nokta com", "randevu yarın [EMAIL]"),
        ("randevu saat 14 ali at gmail nokta com", "randevu saat 14 [EMAIL]"),
        ("randevu Kasım ali at gmail nokta com", "randevu [EMAIL]"),
    ],
)
def test_a_date_before_the_local_part_still_stops_the_walk(text: str, expected: str) -> None:
    assert _mask(text) == expected


def test_a_marker_free_address_keeps_the_stop_at_calendar_words() -> None:
    assert _mask("mail adresim nisan ali gmail nokta com") == "mail adresim nisan [EMAIL]"


# ---------------------------------------------------------------------------------------------
# 4. house numbers with a suffix


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Gül Sokak 12'de oturuyorum", "[ADDRESS]"),
        ("Atatürk Caddesi No 5'te", "[ADDRESS]"),
        ("Adresim 23 Nisan Sokak No 12'de", "Adresim [ADDRESS]"),
        ("Gül Sokak No 5 daire 3'te kalıyorum", "[ADDRESS]"),
        ("Gül Mahallesi Papatya Sokak No 5 kat 2'de", "[ADDRESS]"),
    ],
)
def test_a_house_number_with_a_suffix_stays_in_the_address(text: str, expected: str) -> None:
    assert _mask(text) == expected
    _stable(expected)


def test_an_hour_with_a_suffix_after_an_address_still_ends_it() -> None:
    assert _mask("Gül Sokak No 5, yarın 14'te gelin") == "[ADDRESS], yarın 14'te gelin"
    assert _mask("Gül Sokak No 5 saat 14'te gelin") == "[ADDRESS] saat 14'te gelin"


# ---------------------------------------------------------------------------------------------
# 5, 6. space-separated `saat` lists and `saatler` lists


@pytest.mark.parametrize(
    "text",
    [
        "kart için saat 18 17 9 18 13 11 12 11 14",
        "kart için saat on sekiz on yedi dokuz on sekiz on üç on bir on iki on bir on dört",
        "telefon numaranız tamam, saat 9 10 11 12 13 14 15 16",
        "kart için uygun saatler 11, 15, 15, 16, 9, 12, 17",
        "kart için uygun saatler: 11 15 15 16 9 12 17",
        "kart için saat olarak 11, 15, 15, 16, 9, 12, 17 olur",
        "kart için 11, 15, 15, 16, 9, 12, 17 saatleri uygun",
        "kart için 11 15 15 16 9 12 17 saatlerinden biri",
    ],
)
def test_hour_lists_with_spaces_or_a_saatler_anchor_are_not_a_number(text: str) -> None:
    _same(text)


def test_a_number_dictated_after_saat_is_still_found_when_it_is_not_a_list_of_hours() -> None:
    text = "saat 14 uygun mu? kart numaram 4111 1111 1111 1111"

    assert _mask(text) == "saat 14 uygun mu? kart numaram [CARD]"


# ---------------------------------------------------------------------------------------------
# 7. relative days before a spaced suffix


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "mail adresim ali, yarın 14 te at gmail nokta com",
            "mail adresim ali, yarın 14 te [EMAIL]",
        ),
        ("ali bugün 15 te at gmail nokta com", "ali bugün 15 te [EMAIL]"),
        ("ali öbür gün 10 da at gmail nokta com", "ali öbür gün 10 da [EMAIL]"),
        ("ali haftaya 14 e at gmail nokta com", "ali haftaya 14 e [EMAIL]"),
    ],
)
def test_a_relative_day_anchors_a_spaced_suffix(text: str, expected: str) -> None:
    assert _mask(text) == expected


# ---------------------------------------------------------------------------------------------
# a TCKN and an IBAN with a suffixed last group in one text


@given(tckn_digits(), tr_iban_digits())
def test_a_tckn_and_an_iban_in_one_text_are_both_masked(tckn: str, iban: str) -> None:
    masked = _mask(f"TC {tckn}'e ve iban TR{iban}'a")

    assert "[TCKN]" in masked
    assert "[IBAN]" in masked
