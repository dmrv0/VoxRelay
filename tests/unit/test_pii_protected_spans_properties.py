"""Task 4.6: properties of the structural fix (synthetic strings only).

A booking phrase generated from the temporal grammar, next to a keyword sentence of every fuzzy
family and an `et`/`at` verb phrase, survives byte-identical; real PII planted in the same text is
still masked. The earlier 4.4/4.5 leak properties are untouched and still run.
"""

from hypothesis import given
from hypothesis import strategies as st

from tests.pii_gen import phone_digits, tckn_digits
from tests.pii_temporal_gen import (
    KEYWORD_FAMILIES,
    VERB_PHRASES,
    booking_phrase,
    hour_list,
)
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import mask_text, verify_masked
from voxrelay.pii.model import PiiType

CALL_YEAR = 2027


def _assert_untouched(text: str) -> None:
    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert masked.text == text
    assert masked.entities == ()
    verify_masked(text, CALL_YEAR, pack=TURKISH)


@given(
    booking_phrase(),
    st.sampled_from(KEYWORD_FAMILIES),
    st.sampled_from(VERB_PHRASES),
    st.permutations([0, 1, 2]),
)
def test_a_booking_phrase_survives_any_keyword_sentence_and_verb_phrase(
    phrase: str, keyword: str, verbs: str, order: list[int]
) -> None:
    pieces = [f"Randevu {phrase} olsun.", keyword, verbs]
    text = " ".join(pieces[index] for index in order)

    _assert_untouched(text)


@given(booking_phrase(), st.sampled_from(KEYWORD_FAMILIES))
def test_a_booking_phrase_glued_to_a_keyword_by_a_comma_survives(phrase: str, keyword: str) -> None:
    _assert_untouched(f"{keyword[:-1]}, {phrase}.")
    _assert_untouched(f"{phrase}, {keyword}")


@given(hour_list(), st.sampled_from(KEYWORD_FAMILIES))
def test_random_hour_lists_next_to_a_keyword_stay_byte_identical(hours: str, keyword: str) -> None:
    _assert_untouched(f"{keyword} Uygun saatler: {hours} olabilir.")
    _assert_untouched(f"Uygun saatler: {hours} olabilir. {keyword}")


@given(booking_phrase(), phone_digits(), st.sampled_from(KEYWORD_FAMILIES))
def test_a_phone_planted_next_to_a_booking_phrase_is_masked_and_the_phrase_stays(
    phrase: str, digits: str, keyword: str
) -> None:
    spaced = f"{digits[:4]} {digits[4:7]} {digits[7:9]} {digits[9:]}"
    text = f"{keyword} Randevu {phrase} olsun. Telefon numaram {spaced}, teşekkürler."

    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert f"Randevu {phrase} olsun." in masked.text
    assert PiiType.PHONE in {entity.type for entity in masked.entities}
    assert spaced not in masked.text
    assert "[PHONE]" in masked.text
    assert mask_text(masked.text, reference_year=CALL_YEAR, pack=TURKISH).text == masked.text
    verify_masked(masked.text, CALL_YEAR, pack=TURKISH)


@given(booking_phrase(), tckn_digits(), st.sampled_from(("kimlik numaram", "TC", "tc kimlik")))
def test_a_tckn_planted_next_to_a_booking_phrase_is_masked_and_the_phrase_stays(
    phrase: str, digits: str, cue: str
) -> None:
    text = f"Randevu {phrase} olsun. {cue} {digits} dir."

    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert f"Randevu {phrase} olsun." in masked.text
    assert PiiType.TCKN in {entity.type for entity in masked.entities}
    assert digits not in masked.text


@given(booking_phrase(), st.sampled_from(("ali at gmail nokta com", "ali@gmail.com")))
def test_an_email_planted_after_a_booking_phrase_is_masked_and_the_phrase_stays(
    phrase: str, address: str
) -> None:
    text = f"Randevu {phrase} olsun. Mail adresim {address} tamam."

    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert f"Randevu {phrase} olsun." in masked.text
    assert "[EMAIL]" in masked.text
    assert "ali" not in masked.text
    assert "gmail" not in masked.text
    assert mask_text(masked.text, reference_year=CALL_YEAR, pack=TURKISH).text == masked.text


@given(booking_phrase(), st.sampled_from(("ali at gmail nokta com", "ali@gmail.com")))
def test_an_email_planted_right_after_a_booking_phrase_is_masked_and_the_phrase_stays(
    phrase: str, address: str
) -> None:
    text = f"randevu {phrase}. {address}"

    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert f"randevu {phrase}." in masked.text
    assert "gmail" not in masked.text
    assert "[EMAIL]" in masked.text


@given(
    booking_phrase(),
    st.sampled_from(
        (
            "Gül Mahallesi Papatya Sokak No 5",
            "Moda Mahallesinde oturuyorum",
            "Bağdat Caddesi'nde 45 numarada oturuyorum",
        )
    ),
)
def test_an_address_before_a_booking_phrase_is_masked_and_the_phrase_stays(
    phrase: str, address: str
) -> None:
    text = f"{address}. Randevu {phrase} olsun."

    masked = mask_text(text, reference_year=CALL_YEAR, pack=TURKISH)

    assert f"Randevu {phrase} olsun." in masked.text
    assert PiiType.ADDRESS in {entity.type for entity in masked.entities}
    for word in ("Gül", "Papatya", "Moda", "Bağdat"):
        assert word not in masked.text
