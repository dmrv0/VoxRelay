"""Task 4.4 (H3, M4, M5, L15, L16): names must be masked where they are, and only there.

Synthetic names only (random letter strings and a few fictional ones).
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.pii_gen import (
    ascii_fold,
    capitalized,
    is_plain,
    name_words,
    plain_words,
    tr_lower,
    tr_upper,
    words_in,
)
from voxrelay.pii.lang.tr.names import usable_names
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import mask_text

COMMON = (
    "saat",
    "randevu",
    "ürün",
    "fatura",
    "kargo",
    "sipariş",
    "tarih",
    "müşteri",
    "teslimat",
    "iade",
)
FILL_ONE = "ve sonra gelirim"
FILL_TWO = "diye düşündüm"
APOSTROPHES = ("'", "\u2019", "\u02bc", "\u00b4", "`")
SUFFIXES = ("in", "ın", "e", "de", "dan", "le", "yi", "nin", "ya")
CALENDAR = (
    "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık "
    "Pazartesi Salı Çarşamba Perşembe Cuma Cumartesi Pazar"
).split()
MONTHS = CALENDAR[:12]
WEEKDAYS = CALENDAR[12:]


def _count(word: str, text: str) -> int:
    return words_in(text).count(tr_lower(word))


_FILLER_WORDS = ("geldi", "gitti", "dedi", "dosya")
names = name_words(4, 9).filter(lambda word: tr_lower(word) not in _FILLER_WORDS)
diacritic_names = names.filter(lambda word: ascii_fold(word) != word)

common_word = st.one_of(st.sampled_from(COMMON), plain_words(3, 9)).filter(
    # Builder fix: `name` is the word inside the `[NAME]` tag, so counting it is meaningless.
    lambda w: is_plain(w) and w not in ("sonra", "gelirim", "diye", "düşündüm", "name")
)


# ---------------------------------------------------------------------------------------------
# H3


@given(common_word)
def test_ben_x_masks_only_its_own_occurrence(word: str) -> None:
    cap = capitalized(word)
    text = f"Ben {cap} {FILL_ONE} {word} {FILL_TWO} {word}."

    masked = mask_text(text, pack=TURKISH)

    assert masked.text.startswith("Ben [NAME] ")
    assert _count(word, masked.text) == 2  # noqa: PLR2004
    assert len(masked.entities) == 1


@given(common_word)
def test_ben_x_with_the_llm_naming_x_masks_every_occurrence(word: str) -> None:
    cap = capitalized(word)
    text = f"Ben {cap} {FILL_ONE} {word} {FILL_TWO} {word}."

    masked = mask_text(text, [cap], pack=TURKISH)

    assert _count(word, masked.text) == 0
    assert masked.text.count("[NAME]") == 3  # noqa: PLR2004


@pytest.mark.parametrize("word", ["Saat", "Randevu", "Fatura"])
def test_ben_common_word_examples(word: str) -> None:
    text = f"Ben {word} bilgisi istiyorum, {word.lower()} kaçta, {word.lower()} uygun mu?"

    masked = mask_text(text, pack=TURKISH).text

    assert masked.startswith("Ben [NAME] bilgisi")
    assert masked.count(word.lower()) == 2  # noqa: PLR2004


@given(
    st.one_of(st.just("Ankara"), names),
    st.sampled_from(("'", "\u2019")),
    st.sampled_from(("dan", "den", "tan", "ten", "da", "de", "dayım", "deyim")),
)
def test_ben_place_with_an_ablative_or_locative_suffix_is_not_a_name(
    place: str, apostrophe: str, suffix: str
) -> None:
    text = f"Ben {place}{apostrophe}{suffix} arıyorum."

    assert mask_text(text, pack=TURKISH).text == text


@pytest.mark.parametrize("text", ["Ben Ankara'dan arıyorum", "Ben Ankara'dayım", "Ben İzmir'de"])
def test_ben_place_examples(text: str) -> None:
    assert mask_text(text, pack=TURKISH).text == text


def test_stronger_patterns_still_mask_every_occurrence() -> None:
    text = "Ben Lale geldim. Lale Hanım dedi. Sonra lale çıktı."

    assert (
        mask_text(text, pack=TURKISH).text
        == "Ben [NAME] geldim. [NAME] Hanım dedi. Sonra [NAME] çıktı."
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Benim adım Lale. Lale gitti, lale döndü.",
            "Benim adım [NAME]. [NAME] gitti, [NAME] döndü.",
        ),
        ("Sayın Lale Kaya. Kaya yok, lale var.", "Sayın [NAME] [NAME]. [NAME] yok, [NAME] var."),
        ("İsmim Lale. Lale'ye ilettim.", "İsmim [NAME]. [NAME]'ye ilettim."),
    ],
)
def test_adim_ismim_sayin_patterns_keep_masking_every_occurrence(text: str, expected: str) -> None:
    assert mask_text(text, pack=TURKISH).text == expected


def test_ben_name_later_occurrence_stays_without_a_stronger_signal() -> None:
    text = "Ben Deniz, nasıl yardımcı olabilirim? Deniz'in dosyası hazır."

    assert (
        mask_text(text, pack=TURKISH).text
        == "Ben [NAME], nasıl yardımcı olabilirim? Deniz'in dosyası hazır."
    )


# ---------------------------------------------------------------------------------------------
# M4


@given(names, st.sampled_from(APOSTROPHES), st.sampled_from(SUFFIXES))
def test_llm_name_with_apostrophe_and_suffix_masks_every_bare_occurrence(
    name: str, apostrophe: str, suffix: str
) -> None:
    text = f"{name} geldi, {name}{apostrophe}{suffix} gitti, {tr_upper(name)} dedi."

    masked = mask_text(text, [f"{name}{apostrophe}{suffix}"], pack=TURKISH)

    assert _count(name, masked.text) == 0
    assert masked.text.count("[NAME]") == 3  # noqa: PLR2004


@pytest.mark.parametrize("apostrophe", APOSTROPHES)
def test_usable_names_cut_at_the_first_apostrophe(apostrophe: str) -> None:
    assert usable_names([f"Ahmet{apostrophe}in"]) == ("Ahmet",)
    assert usable_names([f"Zeynep Kaya{apostrophe}nın"]) == ("Zeynep", "Kaya")


@pytest.mark.parametrize("raw", ["Ahmet,", '"Ahmet"', "(Ahmet)", "Ahmet.", "«Ahmet»", "-Ahmet-"])
def test_usable_names_strip_punctuation_at_both_ends(raw: str) -> None:
    assert usable_names([raw]) == ("Ahmet",)


def test_usable_names_split_hyphenated_names_into_parts_and_compound() -> None:
    names = usable_names(["Ayşe-Nur"])

    assert {"Ayşe", "Nur"} <= set(names)


def test_hyphenated_llm_name_is_masked_everywhere() -> None:
    masked = mask_text("Ayşe-Nur geldi, Nur dedi, Ayşe gitti.", ["Ayşe-Nur"], pack=TURKISH).text

    assert "Ayşe" not in masked
    assert "Nur" not in masked


@pytest.mark.parametrize("junk", ["[PHONE]", "'in", "(), ", "[EMAIL]", "---", "[NAME]"])
def test_usable_names_still_reject_placeholders_and_empty_leftovers(junk: str) -> None:
    assert usable_names([junk]) == ()


# ---------------------------------------------------------------------------------------------
# M5


def test_llm_name_that_is_a_month_masks_the_person_not_the_date() -> None:
    text = (
        "Kasım Bey aradı. Randevu 5 Kasım'da, beş Kasım günü, Kasım ayı uygun. "
        "Kasım Bey tekrar aradı."
    )

    assert mask_text(text, ["Kasım"], pack=TURKISH).text == (
        "[NAME] Bey aradı. Randevu 5 Kasım'da, beş Kasım günü, Kasım ayı uygun. "
        "[NAME] Bey tekrar aradı."
    )


def test_llm_name_that_is_a_weekday_next_to_a_title_or_name_part() -> None:
    text = "Cuma Yılmaz aradı, Cuma günü gelin. Cuma Hanım yazdı."

    masked = mask_text(text, ["Cuma", "Yılmaz"], pack=TURKISH).text

    assert masked == "[NAME] [NAME] aradı, Cuma günü gelin. [NAME] Hanım yazdı."


@given(
    st.sampled_from(CALENDAR),
    st.sampled_from(("5", "12", "beş", "on beş", "yirmi")),
)
def test_calendar_word_named_by_the_llm_survives_in_date_contexts(word: str, day: str) -> None:
    tail = "ayı" if word in MONTHS else "günü"
    text = f"Randevu {day} {word}'da, {day} {word}, {word} {tail} uygun mu?"

    assert mask_text(text, [word], pack=TURKISH).text == text


# ---------------------------------------------------------------------------------------------
# L15, L16


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("AHMET BEY aradı. Ahmet geldi.", "[NAME] BEY aradı. [NAME] geldi."),
        ("Sayın AHMET YILMAZ yazdı", "Sayın [NAME] [NAME] yazdı"),
        ("İBRAHİM BEY ile görüştüm", "[NAME] BEY ile görüştüm"),
        ("Adım ZEYNEP, KAYA değil.", "Adım [NAME], KAYA değil."),
    ],
)
def test_upper_case_pattern_names_match(text: str, expected: str) -> None:
    assert mask_text(text, pack=TURKISH).text == expected


@given(diacritic_names)
def test_llm_name_without_diacritics_matches_the_diacritic_spelling(name: str) -> None:
    text = f"{name} geldi, dosya {name}'e gitti."

    masked = mask_text(text, [ascii_fold(name)], pack=TURKISH)

    assert _count(name, masked.text) == 0
    assert masked.text.count("[NAME]") == 2  # noqa: PLR2004


@given(diacritic_names)
def test_llm_name_with_diacritics_matches_the_ascii_spelling(name: str) -> None:
    plain = ascii_fold(name)
    text = f"{plain} geldi, dosya {plain}'e gitti."

    masked = mask_text(text, [name], pack=TURKISH)

    assert _count(plain, masked.text) == 0
    assert masked.text.count("[NAME]") == 2  # noqa: PLR2004


def test_ascii_name_examples() -> None:
    assert mask_text("Ayşe geldi", ["Ayse"], pack=TURKISH).text == "[NAME] geldi"
    assert mask_text("Çağrı geldi", ["Cagri"], pack=TURKISH).text == "[NAME] geldi"
    assert mask_text("Sener geldi", ["Şener"], pack=TURKISH).text == "[NAME] geldi"


def test_folded_matching_keeps_word_boundaries() -> None:
    assert mask_text("Ayşegül geldi", ["Ayse"], pack=TURKISH).text == "Ayşegül geldi"


def test_ben_followed_by_a_placeholder_is_not_a_name() -> None:
    assert mask_text("Ben [NAME] dedi", pack=TURKISH).text == "Ben [NAME] dedi"
