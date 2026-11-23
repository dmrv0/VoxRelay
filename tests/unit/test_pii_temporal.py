"""Task 4.6: the protected spans of booking dates and times (`voxrelay.pii.lang.tr.temporal`, pure).

Synthetic strings only. A protected span is where no fuzzy masking rule may emit anything.
"""

import itertools

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.lang.tr.temporal import (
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


# ---------------------------------------------------------------------------------------------
# clock times


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("randevu 14:30 olsun", "14:30"),
        ("randevu 14.30 olsun", "14.30"),
        ("randevu 9.05 olsun", "9.05"),
        ("randevu 09:05 olsun", "09:05"),
        ("randevu 23:59 olsun", "23:59"),
        ("randevu 0:15 olsun", "0:15"),
        ("randevu 14:30:15 olsun", "14:30:15"),
        ("randevu 14:30'da olsun", "14:30'da"),
        ("randevu 14.30'a alalım", "14.30'a"),
        ("saat 14 olsun", "saat 14"),
        ("Saat 9 olsun", "Saat 9"),
        ("saat 14.30 olsun", "saat 14.30"),
        ("saat 14:30 olsun", "saat 14:30"),
        ("saat on dört olsun", "saat on dört"),
        ("saat on dört buçuk olsun", "saat on dört buçuk"),
        ("saat 3 buçukta olsun", "saat 3 buçukta"),
        ("saat 14'te olsun", "saat 14'te"),
        ("saat 14'e alalım", "saat 14'e"),
        ("saat 14 e alalım", "saat 14 e"),
        ("saat 10 da olsun", "saat 10 da"),
        ("saat 14te olsun", "saat 14te"),
        ("saat onda olsun", "saat onda"),
        ("saat ona alalım", "saat ona"),
        ("saat yirmide olsun", "saat yirmide"),
    ],
)
def test_clock_times_are_protected(text: str, fragment: str) -> None:
    assert _covers(text, fragment)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("randevu 14'te olsun", "14'te"),
        ("randevu 10'da olsun", "10'da"),
        ("randevu 9'a alalım", "9'a"),
        ("randevu 14te olsun", "14te"),
        ("randevu 14ya olsun", "14ya"),
        ("randevu on dörtte olsun", "on dörtte"),
        ("randevu yirmi üçte olsun", "yirmi üçte"),
        ("randevu üç buçukta olsun", "üç buçukta"),
        ("randevu 3 buçuk olsun", "3 buçuk"),
        ("randevu dörtte olsun", "dörtte"),
        ("randevu dörde alalım", "dörde"),
        ("randevu beşe alalım", "beşe"),
        ("randevu ikiye alalım", "ikiye"),
        ("randevu altıda olsun", "altıda"),
        ("randevu on birde olsun", "on birde"),
    ],
)
def test_hours_with_a_time_suffix_are_protected_written_or_spoken(text: str, fragment: str) -> None:
    assert _covers(text, fragment)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("randevu 24:00 olsun", "24:00"),
        ("randevu 14:75 olsun", "14:75"),
        ("randevu 25:30 olsun", "25:30"),
        ("randevu 14.5 olsun", "14.5"),
        ("saat 25 olsun", "25"),
        ("saat 130 olsun", "130"),
        ("aradım 14 e", "14 e"),
        ("0532 212 14 ya 56", "14 ya"),
        ("telefon 25te", "25te"),
        ("randevu 24'te", "24'te"),
    ],
)
def test_things_that_are_not_clock_times_are_not_protected(text: str, fragment: str) -> None:
    assert not _touches(text, fragment)


def test_a_spaced_suffix_needs_saat_or_a_date_before_the_hour() -> None:
    assert not _touches("numara 532 212 14 ya 56", "14 ya")
    assert _covers("5 Kasım 14 e not et", "5 Kasım 14 e")
    assert _covers("6 Kasım 10 da, tamam", "6 Kasım 10 da")
    assert _covers("Salı 14 te olsun", "Salı 14 te")
    assert _covers("Salı günü 14 te olsun", "Salı günü 14 te")


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("saat on, on bir ya da on iki olsun", "saat on, on bir ya da on iki"),
        ("saat 10, 11 veya 12 olsun", "saat 10, 11 veya 12"),
        ("saat 10, 11 ve 12 olsun", "saat 10, 11 ve 12"),
        ("saat 10 ve 12 olsun", "saat 10 ve 12"),
        ("saat 10 ile 12 olsun", "saat 10 ile 12"),
        ("saat 10-11 olsun", "saat 10-11"),
        ("saat 10 - 11 olsun", "saat 10 - 11"),
        ("saat 10.30, 11.30 ya da 12.30 olsun", "saat 10.30, 11.30 ya da 12.30"),
        ("14.00, 15.00 ve 16.00 boş", "14.00, 15.00 ve 16.00"),
        ("10-11 arası olsun", "10-11 arası"),
        ("10 ile 11 arası olsun", "10 ile 11 arası"),
        ("14:00-15:00 arasında olsun", "14:00-15:00 arasında"),
        (
            "saat on, on bir, on iki, on üç, on dört, on beş ya da on altı",
            "saat on, on bir, on iki, on üç, on dört, on beş ya da on altı",
        ),
    ],
)
def test_ranges_and_lists_are_one_protected_span(text: str, fragment: str) -> None:
    assert _covers(text, fragment)


# ---------------------------------------------------------------------------------------------
# dates


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("5 Kasım olsun", "5 Kasım"),
        ("5. Kasım olsun", "5. Kasım"),
        ("05 Kasım olsun", "05 Kasım"),
        ("on beş Kasım olsun", "on beş Kasım"),
        ("yirmi Ekim olsun", "yirmi Ekim"),
        ("15 Mart 2027 olsun", "15 Mart 2027"),
        ("15 Mart 1985 olsun", "15 Mart 1985"),
        ("5 Kasım'da olsun", "5 Kasım'da"),
        ("5 kasımda olsun", "5 kasımda"),
        ("5 Kasıma alalım", "5 Kasıma"),
        ("5 Kasım'dan sonra", "5 Kasım'dan"),
        ("05.03.2027 olsun", "05.03.2027"),
        ("05/03/2027 olsun", "05/03/2027"),
        ("05-03-2027 olsun", "05-03-2027"),
        ("11.03.27 olsun", "11.03.27"),
        ("11 3 2027 olsun", "11 3 2027"),
        ("11 03 2027 olsun", "11 03 2027"),
        ("10, 11, 12 Kasım olsun", "10, 11, 12 Kasım"),
        ("10, 11 ve 12 Kasım olsun", "10, 11 ve 12 Kasım"),
        ("10-11 Kasım olsun", "10-11 Kasım"),
        ("on, on bir, on iki Kasım olsun", "on, on bir, on iki Kasım"),
        ("Kasım olsun", "Kasım"),
        ("kasımda olsun", "kasımda"),
        ("Kasım'da olsun", "Kasım'da"),
        ("Mart 2027 olsun", "Mart 2027"),
        ("Aralık sonu", "Aralık"),
        ("Salı olsun", "Salı"),
        ("Salı günü olsun", "Salı günü"),
        ("cumaya alalım", "cumaya"),
        ("Pazartesi'ye alalım", "Pazartesi'ye"),
        ("Cumartesi olsun", "Cumartesi"),
        ("perşembeden sonra", "perşembeden"),
        ("yarın olsun", "yarın"),
        ("Yarın olsun", "Yarın"),
        ("yarınki toplantı", "yarınki"),
        ("bugün olsun", "bugün"),
        ("öbür gün olsun", "öbür gün"),
        ("haftaya olsun", "haftaya"),
        ("bu hafta olsun", "bu hafta"),
        ("gelecek hafta olsun", "gelecek hafta"),
        ("Salı günü saat 10.30 uygun mu", "Salı günü saat 10.30"),
        ("5 Kasım saat 14:00 uygun mu", "5 Kasım saat 14:00"),
        ("5 Kasım 14 e not et", "5 Kasım 14 e"),
        ("yarın saat 14 e teyit et", "yarın saat 14 e"),
        ("2 gün sonra olsun", "2 gün sonra"),
        ("iki gün sonra olsun", "iki gün sonra"),
        ("bir hafta olsun", "bir hafta"),
        ("3 ay sonra", "3 ay sonra"),
        ("30 dakika sonra", "30 dakika sonra"),
    ],
)
def test_dates_weekdays_and_relative_days_are_protected(text: str, fragment: str) -> None:
    assert _covers(text, fragment)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("salıncak güzel", "salıncak"),
        ("Kasımpaşa güzel", "Kasımpaşa"),
        ("Saat Kulesi güzel", "Saat Kulesi"),
        ("telefon numaram 0532 212 34 56", "0532 212 34 56"),
        ("kart 4111 1111 1111 1111", "4111 1111 1111 1111"),
        ("tc 10000000146 dir", "10000000146"),
        ("iban TR33 0006 1005 1978 6457 8413 26", "TR33 0006 1005 1978 6457 8413 26"),
        ("32 Kasım olsun", "32"),
        ("35.10.2027 olsun", "35.10.2027"),
        ("5.13.2027 olsun", "5.13.2027"),
        ("ali@gmail.com", "ali@gmail.com"),
        ("mart ayı", "ayı"),
    ],
)
def test_other_words_and_numbers_are_not_protected(text: str, fragment: str) -> None:
    assert not _touches(text, fragment)


@pytest.mark.parametrize(
    "text",
    [
        "telefon 0532 18 03 2027",
        "telefon 0532 212 18 03 2027",
        "kart 4111 18 03 2027 55",
        "tc 18 03 2027 7",
        "numara 11.03.27 12",
        "numara 7 11.03.27",
        "numara 1 2 3 5 hafta",
        "numara 12 5 gün",
    ],
)
def test_a_number_inside_a_longer_digit_run_is_not_read_as_a_date(text: str) -> None:
    assert protected_in(text) == ()


def test_a_date_followed_by_a_clock_time_is_still_a_date() -> None:
    assert _covers("05.03.2027 14:00 olsun", "05.03.2027")
    assert _covers("11 3 2027 14.30 olsun", "11 3 2027")


def test_a_date_after_a_clock_time_is_still_a_date() -> None:
    assert _covers("saat 14:30 11 3 2027 olsun", "11 3 2027")
    assert _covers("00:00 10.1.2027 olsun", "10.1.2027")
    assert _covers("14.30 10.1.2027 olsun", "10.1.2027")
    assert not _touches("numara 0532.212 18 03 2027", "18 03 2027")


# ---------------------------------------------------------------------------------------------
# the shape of the result


def test_the_result_is_sorted_disjoint_and_inside_the_text() -> None:
    text = "5 Kasım saat 14:00, yarın 15.30 ya da Salı günü saat on dörtte"

    regions = protected_in(text)

    assert regions
    assert all(isinstance(region, Region) for region in regions)
    for first, second in itertools.pairwise(regions):
        assert first.end < second.start
    assert regions[0].start >= 0
    assert regions[-1].end <= len(text)


def test_neighbouring_expressions_separated_by_a_space_are_merged() -> None:
    text = "Salı günü saat 10.30 uygun mu"

    assert [text[r.start : r.end] for r in protected_in(text)] == ["Salı günü saat 10.30"]


def test_spans_are_in_raw_offsets_through_number_words_and_zero_width_characters() -> None:
    text = "on beş Kasım\u200b saat on dört"

    (region,) = protected_in(text)

    assert text[region.start : region.end] == text


def test_protected_spans_takes_the_normalized_copy_of_the_same_text() -> None:
    text = "yarın saat 14"

    assert protected_spans(text, normalize_numbers(text)) == protected_in(text)
    with pytest.raises(ValueError, match="same text"):
        protected_spans("başka", normalize_numbers(text))


def test_no_expression_no_span() -> None:
    assert protected_in("merhaba nasılsınız") == ()
    assert protected_in("") == ()


# ---------------------------------------------------------------------------------------------
# helper words


def test_booking_words_are_the_calendar_and_booking_words() -> None:
    assert {"kasım", "salı", "yarın", "bugün", "saat"} <= BOOKING_WORDS
    assert BOOKING_PREFIXES == ("randevu", "rezervasyon")


@pytest.mark.parametrize(
    "word",
    ["Kasım", "kasım'da", "Yarın,", "SALI", "saat", "randevumu", "Rezervasyonunuz", "Cuma."],
)
def test_booking_words_are_recognised_with_case_punctuation_and_suffixes(word: str) -> None:
    assert is_booking_word(word)


@pytest.mark.parametrize("word", ["ali", "tamam", "gmail", "net", "", "..."])
def test_other_words_are_not_booking_words(word: str) -> None:
    assert not is_booking_word(word)


# ---------------------------------------------------------------------------------------------
# properties


_WORDS = st.sampled_from(
    ["merhaba", "telefon", "numaram", "kart", "mail", "adres", "yarın", "saat", "5", "14.30", "ve"]
)


@given(st.lists(_WORDS, max_size=12))
def test_protected_spans_are_sorted_disjoint_and_inside_any_text(words: list[str]) -> None:
    text = " ".join(words)

    regions = protected_in(text)

    ends = [region.end for region in regions]
    assert ends == sorted(ends)
    for first, second in itertools.pairwise(regions):
        assert first.end < second.start
    assert all(0 <= region.start < region.end <= len(text) for region in regions)


# ---------------------------------------------------------------------------------------------
# Task 4.7: anchored and bare spans


@pytest.mark.parametrize(
    "text",
    [
        "0532 212 34 12'den arayın",
        "0532 212, 12'ye mesaj",
        "iki yüz on iki, otuz dört, on ikiden",
        "34 (12'den",
        "34-12'de",
        "34.12'de",
        "5, 12'de",
    ],
)
def test_a_bare_suffixed_hour_after_a_digit_group_is_not_protected(text: str) -> None:
    assert protected_in(text) == ()


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("randevu 14'te olsun", "14'te"),
        ("randevu on dörtte olsun", "on dörtte"),
        ("randevu 14:30 15'te olsun", "15'te"),
        ("randevu 5 Kasım 14'te olsun", "14'te"),
        ("randevu 05.03.2027 14'te olsun", "14'te"),
        ("randevu 12'de, 14'te olsun", "14'te"),
        ("randevu dörtte olsun", "dörtte"),
    ],
)
def test_a_bare_suffixed_hour_with_no_digit_group_before_it_is_protected(
    text: str, fragment: str
) -> None:
    assert _covers(text, fragment)


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("saat 18 17 9 18 13 11 12 11 14", "saat 18 17 9 18 13 11 12 11 14"),
        ("saat on sekiz on yedi dokuz", "saat on sekiz on yedi dokuz"),
        ("uygun saatler 11, 15, 15, 16, 9", "saatler 11, 15, 15, 16, 9"),
        ("uygun saatler: 11 15 16", "saatler: 11 15 16"),
        ("saat olarak 11, 15, 16", "saat olarak 11, 15, 16"),
        ("11, 15, 15, 16, 9 saatleri uygun", "11, 15, 15, 16, 9 saatleri"),
        ("11 15 16 saatlerinden biri", "11 15 16 saatlerinden"),
        ("yarın 14 te olsun", "yarın 14 te"),
        ("bugün 14 te olsun", "bugün 14 te"),
        ("öbür gün 10 da olsun", "öbür gün 10 da"),
        ("haftaya 14 e alalım", "haftaya 14 e"),
    ],
)
def test_space_lists_saatler_lists_and_relative_days_are_anchored(text: str, fragment: str) -> None:
    assert _covers(text, fragment)


def test_a_space_list_stops_at_a_number_that_is_not_an_hour() -> None:
    text = "saat 14 0532 212 34 56"

    assert [text[r.start : r.end] for r in protected_in(text)] == ["saat 14"]


def test_is_calendar_word_takes_months_and_weekdays_with_suffixes_only() -> None:
    assert is_calendar_word("nisan")
    assert is_calendar_word("Kasımda")
    assert is_calendar_word("cuma")
    assert not is_calendar_word("yarın")
    assert not is_calendar_word("saat")
    assert not is_calendar_word("nisanlı")
    assert not is_calendar_word("")


def test_raw_spans_maps_the_normalized_ranges() -> None:
    text = "on beş Kasım olsun"
    norm = normalize_numbers(text)

    assert raw_spans(norm, protected_ranges(norm)) == protected_spans(text, norm)


def test_a_group_that_only_looks_like_the_start_of_a_clock_time_is_a_neighbour() -> None:
    assert protected_in("Beni 10.01.00.00.068'den") == ()
    assert _covers("05.03.2027 14.30 olsun", "05.03.2027")
    assert not _touches("numara 10.01.00.00.068", "10.01.00")
