"""Task 4.4: branch-level cases for the keyword-anchored kinds (plates, birth dates, addresses)."""

import pytest

from voxrelay.pii.lang.tr.kinds import kind_spans
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import mask_text
from voxrelay.pii.model import Detector, PiiType, Span

TWO_ADDRESSES = 2


@pytest.mark.parametrize(
    "text",
    [
        "34 abc 123 numaralı kutu",  # lower case without the keyword is not a plate
        "25 tl 100 gram",
        "plaka diye bir şey yok ama 34 abc 123 var burada hem de çok uzak bir yerde 40",
    ],
)
def test_lower_case_plate_shape_without_a_nearby_keyword_is_left_alone(text: str) -> None:
    assert mask_text(text, pack=TURKISH).text == text


def test_upper_case_plate_needs_no_keyword_and_uses_the_regex_detector() -> None:
    (span,) = kind_spans("aracım 34 ABC 123 olacak", ())

    assert (span.type, span.detector) == (PiiType.PLATE, Detector.REGEX)


def test_plate_after_the_keyword_uses_the_context_detector() -> None:
    (span,) = kind_spans("plaka 34 abc 123", ())

    assert (span.type, span.detector) == (PiiType.PLATE, Detector.CONTEXT)


def test_a_plate_overlapping_a_taken_span_is_skipped() -> None:
    taken = (Span(0, 5, PiiType.NUMBER, Detector.CONTEXT),)

    assert kind_spans("34 ABC 123", taken) == ()


def test_a_birth_date_overlapping_a_taken_span_is_skipped() -> None:
    text = "doğum tarihim 15.03.1985"
    taken = (Span(14, 24, PiiType.NUMBER, Detector.CONTEXT),)

    assert kind_spans(text, taken) == ()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Gül Mah. Papatya Sok. No 5 Kadıköy. Evet.", "[ADDRESS]. Evet."),
        ("Lale Cad. Gül Sok. 5. Evet.", "[ADDRESS]. Evet."),
    ],
)
def test_abbreviations_between_capitalised_words_are_street_keywords(
    text: str, expected: str
) -> None:
    assert mask_text(text, pack=TURKISH).text == expected


@pytest.mark.parametrize(
    "text",
    [
        "bunu şuraya sok.",
        "bence apt. diye yazılır",
        "mah. diye kısaltılır",
        "sok.",
    ],
)
def test_abbreviations_without_capitalised_neighbours_are_not_addresses(text: str) -> None:
    assert mask_text(text, pack=TURKISH).text == text


def test_an_abbreviation_before_a_capitalised_word_starts_an_address() -> None:
    assert mask_text("Evim mah. Papatya sokağında", pack=TURKISH).text == "[ADDRESS]"


def test_extenders_after_the_token_cap_are_part_of_the_address() -> None:
    filler = " ".join(f"w{i}" for i in range(11))
    text = f"Gül Mahallesi {filler} no 5 daire 3 sonra tamam"

    masked = mask_text(text, pack=TURKISH).text

    assert masked == "[ADDRESS] sonra tamam"


def test_an_extender_at_the_very_end_does_not_run_past_the_text() -> None:
    filler = " ".join(f"w{i}" for i in range(11))

    assert mask_text(f"Gül Mahallesi {filler} no", pack=TURKISH).text == "[ADDRESS]"


def test_extenders_never_start_an_address() -> None:
    text = "no 5 kat 3 daire 2 numaralı yer"

    assert mask_text(text, pack=TURKISH).text == text


def test_two_addresses_in_one_text() -> None:
    text = "Gül Sokak 5. Sonra Papatya Caddesi 7 yani."

    masked = mask_text(text, pack=TURKISH).text

    assert masked.count("[ADDRESS]") == TWO_ADDRESSES
    assert "Papatya" not in masked


def test_an_address_is_cut_around_a_number_inside_it() -> None:
    text = "Gül Mahallesi 5. sokak telefon 0532 123 45 67 Kadıköy"

    masked = mask_text(text, pack=TURKISH).text

    assert "[PHONE]" in masked
    assert "Kadıköy" not in masked
    assert "0532" not in masked


def test_an_address_that_is_only_a_blocked_range_leaves_no_empty_span() -> None:
    taken = (Span(0, 30, PiiType.EMAIL, Detector.REGEX),)

    assert kind_spans("Gül Mahallesi Papatya Sokak 5", taken) == ()


def test_an_address_cut_around_a_blocked_range_keeps_both_parts() -> None:
    text = "Gül Mahallesi a@b.co  Kadıköy"
    taken = (Span(14, 20, PiiType.EMAIL, Detector.REGEX),)

    spans = [s for s in kind_spans(text, taken) if s.type is PiiType.ADDRESS]

    assert [(s.start, s.end) for s in spans] == [(0, 13), (22, 29)]


def test_a_part_that_is_only_whitespace_is_dropped() -> None:
    text = "Gül Mahallesi AAAA BBBB"
    taken = (
        Span(14, 18, PiiType.EMAIL, Detector.REGEX),
        Span(19, 23, PiiType.EMAIL, Detector.REGEX),
    )

    spans = [s for s in kind_spans(text, taken) if s.type is PiiType.ADDRESS]

    assert [(s.start, s.end) for s in spans] == [(0, 13)]
