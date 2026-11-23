"""Task 4.6: each repro of the third review of `a162f58` (synthetic strings only).

Booking dates and times are recognised first (`voxrelay.pii.lang.tr.temporal`) and no fuzzy rule may
mask inside them; real PII planted next to them is still masked. A booking phrase that is masked,
or an address left in clear, is a defect.
"""

import time

import pytest

from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.lang.tr.residual import has_email_residue
from voxrelay.pii.masker import MaskIncomplete, mask_text, verify_masked
from voxrelay.pii.model import PiiType

CALL_YEAR = 2027
MAX_SECONDS = 2.0


def _stable(text: str) -> None:
    """The masked text is a fixed point and passes the final check."""
    assert mask_text(text, reference_year=CALL_YEAR, pack=TURKISH).text == text
    verify_masked(text, CALL_YEAR, pack=TURKISH)


def _same(text: str) -> None:
    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)
    assert masked.text == text
    assert masked.entities == ()
    verify_masked(text, CALL_YEAR, pack=TURKISH)


# ---------------------------------------------------------------------------------------------
# 1. read-back join over-mask (hour lists near `kart`), L10 performance


@pytest.mark.parametrize(
    "text",
    [
        "Kartınızla ödeme yapabilirsiniz, saat 12, 15, 17, 11, 10, 17, 14 uygun mu?",
        "Kartınızla ödeme yapabilirsiniz, saat 10, 11, 12, 10, 14, 10, 14, 17, 16 uygun mu?",
        "Kartınızla ödeme yapabilirsiniz, saat 16, 14, 16, 16, 15, 16, 13, 15 uygun mu?",
        "Kartınızla ödeme yapabilirsiniz, saat 11, 14, 11, 17, 17, 17, 16 uygun mu?",
        "kart bilgisi gerekmiyor, 14.00, 15.00, 16.00, 17.00, 10.00, 11.00 ve 12.00 boş",
    ],
)
def test_hour_lists_next_to_card_words_are_not_a_card_or_a_number(text: str) -> None:
    _same(text)


def test_a_card_dictated_in_four_digit_groups_across_read_back_words_is_still_masked() -> None:
    text = "kart numaram 4111. Aldım. 1111. Aldım. 1111. Aldım. 1111 teşekkürler"

    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert PiiType.CARD in {entity.type for entity in masked.entities}
    assert "1111" not in masked.text
    _stable(masked.text)


def test_a_card_cannot_come_from_short_dictation_groups() -> None:
    # 12, 15, 17, ... pass Luhn as one number, but groups of two digits are never a card
    text = "kart numaram 12. Aldım. 15. Aldım. 17. Aldım. 11. Aldım. 10. Aldım. 17. Aldım. 14"

    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert PiiType.CARD not in {entity.type for entity in masked.entities}


def test_a_long_run_of_one_word_repeated_is_fast() -> None:
    started = time.perf_counter()
    mask_text("telefon bir " * 1000, pack=TURKISH)
    assert time.perf_counter() - started < MAX_SECONDS


def test_a_long_run_of_short_dictation_pieces_is_fast() -> None:
    started = time.perf_counter()
    mask_text("telefon on bir. " * 400, pack=TURKISH)
    assert time.perf_counter() - started < MAX_SECONDS


# ---------------------------------------------------------------------------------------------
# 2. e-mail local-part walk eats dates and `et` verbs


@pytest.mark.parametrize(
    "text",
    [
        "Mail adresimi biliyorsunuz, randevumu 5 Kasım 14 e not et lütfen",
        "mail adresimi biliyorsunuz, randevuyu 5 Kasım saat 14 e teyit et lütfen",
        "mail adresime 5 kasımda teslim et lütfen",
        "mail adresinizi teyit et lütfen",
        "mail adresim yok at bakalım",
        "mail adresimi iptal et lütfen",
        "e-posta adresinizi kontrol et lütfen",
    ],
)
def test_et_and_at_verbs_after_a_mail_word_are_not_an_address(text: str) -> None:
    _same(text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Mailinize bakın, randevunuz 6 Kasım 10 da, ali at gmail nokta com",
            "Mailinize bakın, randevunuz 6 Kasım 10 da, [EMAIL]",
        ),
        ("randevu 5 Kasım ali at gmail nokta com", "randevu 5 Kasım [EMAIL]"),
        ("randevu 5 Kasım ali@gmail.com", "randevu 5 Kasım [EMAIL]"),
        (
            "randevu yarın saat 14:00 mail adresim ali at gmail nokta com tamam",
            "randevu yarın saat 14:00 mail adresim [EMAIL] tamam",
        ),
    ],
)
def test_the_local_part_walk_stops_at_the_booking_and_the_address_is_still_masked(
    text: str, expected: str
) -> None:
    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert masked.text == expected
    _stable(masked.text)


# ---------------------------------------------------------------------------------------------
# 3. an hour read as a two-digit year after `doğum günü`


@pytest.mark.parametrize(
    "text",
    [
        "doğum günüm için 5 Kasım 14'te gelelim",
        "Kızımın doğum günü 7 Kasım on dörtte uygun mu",
        "doğum günü için 3 Kasım 10 da randevu",
    ],
)
@pytest.mark.parametrize("year", [None, CALL_YEAR])
def test_an_hour_after_a_date_is_never_the_birth_year(text: str, year: int | None) -> None:
    masked = mask_text(text, reference_year=year, pack=TURKISH)

    assert masked.text == text
    assert masked.entities == ()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("doğum günüm 15 Mart 1985 idi", "doğum günüm [DOB] idi"),
        ("doğum günüm 15.03.85 idi", "doğum günüm [DOB] idi"),
        ("doğum tarihim 15 Mart 85", "doğum tarihim [DOB]"),
        ("doğdum 15 Mart 85", "doğdum [DOB]"),
    ],
)
def test_birth_years_still_count_where_they_did(text: str, expected: str) -> None:
    assert mask_text(text, reference_year=CALL_YEAR, pack=TURKISH).text == expected


def test_a_dotted_short_year_followed_by_a_time_suffix_is_not_a_birth_date() -> None:
    _same("doğum günü 5.11.14'te")


# ---------------------------------------------------------------------------------------------
# 4. inflected street forms leak


@pytest.mark.parametrize(
    ("text", "gone"),
    [
        ("Moda Mahallesinde oturuyorum", ("Moda", "Mahallesinde")),
        ("Bağdat Caddesi'nde 45 numarada oturuyorum", ("Bağdat", "Caddesi", "45")),
        ("Gül Sokağında 12 numara, daire 5", ("Gül", "Sokağında", "12")),
        ("Papatya Apartmanında kat 3 daire 5", ("Papatya", "Apartmanında", "kat")),
        ("Çiçek Sokağı'nda oturuyorum", ("Çiçek", "Sokağı")),
        ("Atatürk Bulvarı'na gidin", ("Atatürk", "Bulvarı")),
        ("Cicek Sokaginda 7 numara", ("Cicek", "Sokaginda")),
    ],
)
def test_inflected_street_forms_are_masked(text: str, gone: tuple[str, ...]) -> None:
    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert PiiType.ADDRESS in {entity.type for entity in masked.entities}
    for word in gone:
        assert word not in masked.text
    _stable(masked.text)


@pytest.mark.parametrize(
    "text",
    [
        "Sokakta yürürken aradım,",
        "Bu cadde çok kalabalık,",
        "Apartmandayım şu an,",
        "Mahallemizdeki şube için",
        "Her sokak aynı",
        "bu sokak kalabalık",
        "Caddede yürüyorum",
    ],
)
def test_forms_without_a_possessive_or_a_name_are_not_addresses(text: str) -> None:
    _same(text)


@pytest.mark.parametrize(
    ("text", "gone"),
    [
        ("Atatürk Bulvarı 19 Mayıs Caddesi No 5", ("Mayıs", "Atatürk", "Caddesi", "No 5")),
        ("Gül Mahallesi Saat Kulesi yanı No 5", ("Saat", "Kulesi", "No 5", "yanı")),
    ],
)
def test_a_started_address_runs_through_a_date_like_street_name(
    text: str, gone: tuple[str, ...]
) -> None:
    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert masked.text == "[ADDRESS]"
    for word in gone:
        assert word not in masked.text


def test_a_booking_after_a_started_address_is_still_left_alone() -> None:
    text = "Gül Mahallesi Saat Kulesi yanı No 5, yarın saat 14:00 uygun mu?"

    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert masked.text == "[ADDRESS], yarın saat 14:00 uygun mu?"


# ---------------------------------------------------------------------------------------------
# 5. spoken hour lists are not a NUMBER


@pytest.mark.parametrize(
    "text",
    [
        "telefonunuza mesaj atarız, saat on, on bir, on iki, on üç, on dört, on beş ya da on altı",
        "telefonunuza mesaj atarız, saat 10, 11, 12, 13, 14, 15 ya da 16 olabilir",
        "numaranızı aldım, saat on, on bir ya da on iki",
        "kart ile ödeme, Perşembe 14.00, 15.00 ve 16.00 boş",
    ],
)
def test_hour_lists_are_not_a_number(text: str) -> None:
    _same(text)


# ---------------------------------------------------------------------------------------------
# 6, 7. residual false `mask_incomplete`, marked + `net` over-mask


@pytest.mark.parametrize(
    "text",
    [
        "Şuna dikkat et: bu nokta net.",
        "Teşekkür et ona, bence bu nokta net.",
        "Bunu not et; bu nokta net.",
        "Kontrol et. Nokta. Net değil.",
    ],
)
def test_the_residue_check_stays_quiet_on_a_sentence_with_et_and_nokta_net(text: str) -> None:
    assert not has_email_residue(text)
    _same(text)


@pytest.mark.parametrize(
    "text",
    [
        "Kontrol et, bu nokta net değil.",
        "Mesaj at, bu nokta net mi?",
        "Adresinize geleceğiz ama şu nokta net olsun",
        "mail adresim yok, tek nokta net",
    ],
)
def test_a_demonstrative_before_nokta_net_is_not_an_address(text: str) -> None:
    _same(text)


def test_a_real_dictated_address_still_trips_the_residue_check() -> None:
    assert has_email_residue("mail adresim ali at gmail nokta com")
    assert has_email_residue("mail adresim ali nokta yılmaz at gmail nokta com")
    assert has_email_residue("mail adresim gmail nokta com")
    assert has_email_residue("mail adresim ali at gmail nokta com nokta tr")
    assert has_email_residue("mail adresim ali at hotmail nokta net nokta tr")
    assert has_email_residue("e-posta ali@gmail.com")
    with pytest.raises(MaskIncomplete):
        verify_masked("mail adresim ali at gmail nokta com", CALL_YEAR, pack=TURKISH)


# ---------------------------------------------------------------------------------------------
# 8, 9. a TLD after `com.`, an attached dot


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Mail adresim ali at gmail nokta com. yarın 14:00",
            "Mail adresim [EMAIL]. yarın 14:00",
        ),
        ("ali@gmail.com. kasım 5 te", "[EMAIL]. kasım 5 te"),
        ("adresim ali at gmail nokta com. saat 14", "adresim [EMAIL]. saat 14"),
        ("mail adresim ali@gmail.com. saat 14.30 olsun", "mail adresim [EMAIL]. saat 14.30 olsun"),
        ("ali@gmail.com. Tamam", "[EMAIL]. Tamam"),
        ("ali@gmail. com tamam", "[EMAIL] tamam"),
    ],
)
def test_a_booking_word_after_the_dot_is_not_the_tld(text: str, expected: str) -> None:
    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert masked.text == expected
    _stable(masked.text)


@pytest.mark.parametrize(
    "text",
    [
        "mail adresim yok. Kontrol ettim.Sonra aradım",
        "adresimi yazdım.Tamam",
        "mail adresim yok.Tamam",
    ],
)
def test_an_attached_dot_before_a_capitalised_word_is_a_sentence_break(text: str) -> None:
    _same(text)


def test_an_attached_dot_after_a_marker_is_still_an_address() -> None:
    masked = mask_text(
        "mail adresim ali at gmail.Com tamam", reference_year=CALL_YEAR, pack=TURKISH
    )

    assert masked.text == "mail adresim [EMAIL] tamam"


# ---------------------------------------------------------------------------------------------
# 11. strong name patterns on the Cf-dropped copy


@pytest.mark.parametrize(
    "text",
    [
        "Ah\u200bmet Bey geldi",
        "adım Ah\u200bmet Yıl\u200bmaz",
        "Sayın Ah‍met",
    ],
)
def test_a_name_with_a_zero_width_character_is_masked_by_the_strong_patterns(text: str) -> None:
    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert PiiType.NAME in {entity.type for entity in masked.entities}
    for part in ("Ah", "met", "Yıl", "maz"):
        assert part not in masked.text
    _stable(masked.text)
