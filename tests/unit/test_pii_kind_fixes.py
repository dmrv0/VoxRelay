"""Task 4.4 (M9): licence plates, birth dates and addresses; booking phrases stay untouched.

Synthetic, fictional values only.
"""

import pytest

from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import deterministic_spans, mask_text, verify_masked
from voxrelay.pii.model import PiiType, placeholder

ADDRESS_TAG = "[ADDRESS]"
BOOKING_PHRASES = (
    "5 Kasım saat 14:00",
    "yarın saat üçte",
    "Salı günü saat 10.30 uygun mu?",
    "05.03.2027 tarihinde randevu olsun",
    "on beş Kasım saat on dörtte",
    "Randevu için 12 Kasım Perşembe saat 16:00 olsun, teşekkürler.",
)


def _stable(masked: str) -> None:
    assert mask_text(masked, pack=TURKISH).text == masked
    verify_masked(masked, pack=TURKISH)


def test_new_entity_types_and_placeholders() -> None:
    assert PiiType("PLATE").value == "PLATE"
    assert PiiType("DOB").value == "DOB"
    assert PiiType("ADDRESS").value == "ADDRESS"
    assert [placeholder(t) for t in (PiiType("PLATE"), PiiType("DOB"), PiiType("ADDRESS"))] == [
        "[PLATE]",
        "[DOB]",
        "[ADDRESS]",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Aracımın plakası 34 ABC 123.", "Aracımın plakası [PLATE]."),
        ("plakam 06 ab 1234", "plakam [PLATE]"),
        ("plaka 34 Ç 1234 olacak", "plaka [PLATE] olacak"),
        ("plakam 34ABC123 tamam", "plakam [PLATE] tamam"),
        ("plaka 07 ÖZ 55, görüşürüz", "plaka [PLATE], görüşürüz"),
    ],
)
def test_licence_plates_after_the_keyword_are_masked(text: str, expected: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == expected
    assert [e.type for e in masked.entities] == [PiiType("PLATE")]
    _stable(masked.text)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Doğum tarihim 15.03.1985.", "Doğum tarihim [DOB]."),
        ("doğum tarihi 15/03/1985 olarak geçiyor", "doğum tarihi [DOB] olarak geçiyor"),
        ("Doğdum 15 Mart 1985.", "Doğdum [DOB]."),
    ],
)
def test_birth_dates_after_the_keyword_are_masked(text: str, expected: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == expected
    assert [e.type for e in masked.entities] == [PiiType("DOB")]
    _stable(masked.text)


def test_spoken_birth_date_is_masked() -> None:
    masked = mask_text("doğum tarihim on beş mart bin dokuz yüz seksen beş.", pack=TURKISH).text

    assert "[DOB]" in masked
    for leaked in ("mart", "seksen", "dokuz", "beş"):
        assert leaked not in masked
    _stable(masked)


def test_booking_date_next_to_a_birth_date_is_untouched() -> None:
    text = "Doğum tarihim 15.03.1985. Randevu için 5 Kasım saat 14:00 uygun mu?"

    assert mask_text(text, pack=TURKISH).text == (
        "Doğum tarihim [DOB]. Randevu için 5 Kasım saat 14:00 uygun mu?"
    )


@pytest.mark.parametrize("phrase", BOOKING_PHRASES)
def test_booking_dates_and_times_stay_byte_identical(phrase: str) -> None:
    masked = mask_text(phrase, pack=TURKISH)

    assert masked.text == phrase
    assert masked.entities == ()
    assert deterministic_spans(phrase, pack=TURKISH) == ()


def test_address_is_masked_to_the_sentence_end() -> None:
    text = "Evim Gül Mahallesi Papatya Sokak numara 5 daire 3 Kadıköy. Teşekkürler."

    masked = mask_text(text, pack=TURKISH)

    assert ADDRESS_TAG in masked.text
    for leaked in ("Papatya", "Sokak", "daire", "Kadıköy"):
        assert leaked not in masked.text
    assert masked.text.endswith(" Teşekkürler.")
    assert PiiType("ADDRESS") in {e.type for e in masked.entities}
    _stable(masked.text)


def test_address_with_cadde_and_bulvar_keywords() -> None:
    first = mask_text("Atatürk Bulvarı no 12 kat 4 daire 8. İyi günler.", pack=TURKISH).text
    second = mask_text("Çiçek Caddesi Lale Apartmanı no 7. Tamam.", pack=TURKISH).text

    assert ADDRESS_TAG in first
    assert "Bulvarı" not in first
    assert "daire" not in first
    assert first.endswith(" İyi günler.")
    assert ADDRESS_TAG in second
    assert "Apartmanı" not in second
    assert second.endswith(" Tamam.")


FILLER_TAIL = (
    "alfa beta gama delta epsilon zeta eta teta iota kappa lambda mü nü ksi omikron pi rho "
    "sigma tau ipsilon"
).split()


def test_address_without_a_sentence_end_stops_after_twelve_tokens() -> None:
    masked = mask_text("Gül Mahallesi " + " ".join(FILLER_TAIL), pack=TURKISH).text

    assert ADDRESS_TAG in masked
    assert masked.endswith(" ".join(FILLER_TAIL[-4:]))
    assert "alfa" not in masked


def test_plain_sentences_without_address_keywords_are_untouched() -> None:
    text = "Randevu için yarın saat üçte uygun mu? Teşekkürler, iyi günler."

    assert mask_text(text, pack=TURKISH).text == text
