"""Task 4.4: branch-level cases for the detection copy, weak names and the masker glue."""

import pytest

from voxrelay.pii.lang.tr.context import context_spans
from voxrelay.pii.lang.tr.detect import DigitRun
from voxrelay.pii.lang.tr.numbers import is_number_word, normalize_numbers
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import mask_text
from voxrelay.pii.model import Detector, PiiType, Span
from voxrelay.pii.text import ascii_fold


def test_ascii_fold_strips_diacritics_and_keeps_length() -> None:
    text = "ÇĞİÖŞÜ çğıöşü Iı âîû"

    assert ascii_fold(text) == "cgiosu cgiosu ii aiu"
    assert len(ascii_fold(text)) == len(text)


def test_is_number_word_ignores_case_and_diacritics() -> None:
    assert is_number_word("BEŞ")
    assert is_number_word("bes")
    assert not is_number_word("beşi")


def test_a_very_long_letter_token_is_not_split_into_number_words() -> None:
    token = "bir" * 30

    assert normalize_numbers(token).text == token


def test_a_letter_token_that_is_only_partly_number_words_is_left_alone() -> None:
    assert normalize_numbers("biraz birbirx").text == "biraz birbirx"


def test_joined_number_words_become_one_number() -> None:
    normalized = normalize_numbers("numara beşyüzotuziki")

    assert normalized.text == "numara 532"


def test_zero_width_inside_a_number_word_group_is_swallowed_by_the_group() -> None:
    text = "tel be\u200bş yüz"

    normalized = normalize_numbers(text)

    assert normalized.text == "tel 500"
    assert normalized.to_raw(4, 7) == (4, len(text))


def test_zero_width_between_digits_is_dropped_from_the_copy_but_kept_in_offsets() -> None:
    text = "05\u200b32"

    normalized = normalize_numbers(text)

    assert normalized.text == "0532"
    assert normalized.to_raw(0, 4) == (0, 5)
    assert normalized.to_raw(2, 3) == (3, 4)


def test_words_false_keeps_number_words_but_still_folds_unicode() -> None:
    normalized = normalize_numbers("beş \u0665\u00a0x", words=False)

    assert normalized.text == "beş 5 x"
    assert normalized.replacements == ()


def test_a_ben_name_after_a_masked_number_is_still_masked_in_place() -> None:
    text = "telefonum 0532 123 45 67 tamam. Ben Saat, saat dört."

    masked = mask_text(text, pack=TURKISH).text

    assert masked == "telefonum [PHONE] tamam. Ben [NAME], saat dört."


def test_a_ben_name_between_two_masked_values() -> None:
    text = "kart 4111 1111 1111 1111 Ben Lale iban TR33 0006 1005 1978 6457 8413 26 lale"

    masked = mask_text(text, pack=TURKISH).text

    assert masked == "kart [CARD] Ben [NAME] iban [IBAN] lale"


def test_a_ben_name_the_llm_also_names_is_masked_everywhere() -> None:
    assert (
        mask_text("Ben Lale, lale geldi", ["Lale"], pack=TURKISH).text == "Ben [NAME], [NAME] geldi"
    )


def test_a_card_shaped_slice_of_an_iban_dictated_with_pauses_is_not_masked_alone() -> None:
    text = "IBAN TR 4700 ııı 00000 00000000 0000000 tamam"

    masked = mask_text(text, pack=TURKISH).text

    assert not any(char.isdigit() for char in masked)
    assert masked.startswith("IBAN [")
    assert masked.endswith("tamam")


def test_a_run_after_a_non_filler_word_is_not_part_of_the_iban_chain() -> None:
    text = "TR 4700 ve sonra 4111 1111 1111 1111"

    masked = mask_text(text, pack=TURKISH).text

    assert "[CARD]" in masked


def test_a_run_reaching_into_an_email_keeps_its_digits_outside_it() -> None:
    text = "kimlik numaram 10000000145, on kişi zeynep.kaya@example.com "

    assert mask_text(text, pack=TURKISH).text == "kimlik numaram [NUMBER], [EMAIL] "


def test_the_piece_of_a_run_between_two_claimed_spans_without_digits_is_ignored() -> None:
    text = "numara 12345678, 90"
    run = DigitRun(7, 19, "1234567890")
    claimed = (
        Span(7, 15, PiiType.EMAIL, Detector.REGEX),
        Span(17, 19, PiiType.EMAIL, Detector.REGEX),
    )

    assert context_spans(text, claimed, [run]) == ()


# ---------------------------------------------------------------------------------------------
# Task 4.7: a number word with a case suffix after another number word (`on ikiden`)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("otuz dört, on ikiden arıyorum", "34, 12den arıyorum"),
        ("kırk dörtten", "44ten"),
        ("beş sıfırdan", "5 0dan"),
        ("iki ikiye gittim", "2 2ye gittim"),
        ("sıfır sıfırda", "0 0da"),
        ("on dörtte", "14te"),
        ("yirmi üçte gel", "23te gel"),
        ("bina ona", "bina ona"),
        ("beş bina", "5 bina"),
        ("telefon ona", "telefon ona"),
        ("beş merhaba ona", "5 merhaba ona"),
        ("dörtte", "dörtte"),
        ("100 000 004 elliden", "100 000 004 50den"),
        ("0532, 212 34 on ikiden", "0532, 212 34 12den"),
        ("12 ona", "12 10a"),
        ("merhaba ona", "merhaba ona"),
    ],
)
def test_a_suffixed_number_word_after_a_number_word_is_its_digits_and_the_suffix(
    text: str, expected: str
) -> None:
    assert normalize_numbers(text).text == expected


def test_the_suffix_stays_outside_the_mapped_range() -> None:
    text = "otuz dört, on ikiden"
    norm = normalize_numbers(text)

    start = norm.text.index("12")
    raw = norm.to_raw(start, start + 2)

    assert text[raw[0] : raw[1]] == "on iki"
