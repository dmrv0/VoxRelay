"""Task 4.1: Turkish number-word normalizer and its offset map (pure)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.lang.tr.numbers import NUMBER_WORDS, normalize_numbers
from voxrelay.pii.text import tr_casefold

MARKER = "SENTETIKMARKERQX"


def test_number_words_table() -> None:
    expected = {
        "sıfır": 0,
        "bir": 1,
        "iki": 2,
        "üç": 3,
        "dört": 4,
        "beş": 5,
        "altı": 6,
        "yedi": 7,
        "sekiz": 8,
        "dokuz": 9,
        "on": 10,
        "yirmi": 20,
        "otuz": 30,
        "kırk": 40,
        "elli": 50,
        "altmış": 60,
        "yetmiş": 70,
        "seksen": 80,
        "doksan": 90,
        "yüz": 100,
        "bin": 1000,
    }
    assert dict(NUMBER_WORDS) == expected


def test_spelled_out_phone() -> None:
    text = "numaram sıfır beş yüz otuz iki yüz yirmi üç kırk beş altmış yedi"

    assert normalize_numbers(text).text == "numaram 0 532 123 45 67"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("kırk iki", "42"),
        ("doksan", "90"),
        ("yüz", "100"),
        ("iki yüz", "200"),
        ("yüz bir", "101"),
        ("on bir", "11"),
        ("beş yüz otuz iki", "532"),
        ("iki bin yirmi altı", "2026"),
        ("on beş bin", "15000"),
        ("bin", "1000"),
        ("sıfır", "0"),
        ("sıfır sıfır", "0 0"),
        ("beş üç iki", "5 3 2"),
        ("otuz iki kırk beş", "32 45"),
        ("kırk beş yüz", "45 100"),
        ("iki yüz yüz", "200 100"),
        ("bin bin", "1000 1000"),
    ],
)
def test_compound_numbers(text: str, expected: str) -> None:
    assert normalize_numbers(text).text == expected


@pytest.mark.parametrize(
    ("text", "expected"), [("BEŞ", "5"), ("ALTI", "6"), ("İKİ", "2"), ("SEKİZ", "8")]
)
def test_case_and_turkish_letters(text: str, expected: str) -> None:
    assert normalize_numbers(text).text == expected


@pytest.mark.parametrize("word", ["üçte", "beşi", "ikinci", "onlar", "Bindik", "altında"])
def test_inflected_and_embedded_words_untouched(word: str) -> None:
    assert normalize_numbers(word).text == word


def test_word_next_to_number_word() -> None:
    assert normalize_numbers("yüzde on").text == "yüzde 10"


def test_non_space_separator_closes_group() -> None:
    assert normalize_numbers("otuz, iki").text == "30, 2"
    assert normalize_numbers("otuz-iki").text == "30-2"


def test_article_bir_is_converted() -> None:
    assert normalize_numbers("bir görüşme").text == "1 görüşme"


def test_to_raw_maps_back() -> None:
    normalized = normalize_numbers("numaram sıfır beş")

    assert normalized.text == "numaram 0 5"
    assert normalized.to_raw(8, 11) == (8, 17)
    assert normalized.to_raw(10, 11) == (14, 17)
    assert normalized.to_raw(9, 10) == (13, 14)
    assert normalized.to_raw(0, 7) == (0, 7)
    with pytest.raises(ValueError, match="invalid range"):
        normalized.to_raw(0, 99)


def test_to_raw_rejects_reversed_and_negative_ranges() -> None:
    normalized = normalize_numbers("numaram sıfır beş")

    with pytest.raises(ValueError, match="invalid range"):
        normalized.to_raw(5, 4)
    with pytest.raises(ValueError, match="invalid range"):
        normalized.to_raw(-1, 3)


@given(st.text(alphabet="xyzqç .", max_size=30), st.data())
def test_identity_without_number_words(raw: str, data: st.DataObject) -> None:
    normalized = normalize_numbers(raw)
    start = data.draw(st.integers(min_value=0, max_value=len(raw)))
    end = data.draw(st.integers(min_value=start, max_value=len(raw)))

    assert normalized.text == raw
    assert normalized.replacements == ()
    assert normalized.to_raw(start, end) == (start, end)


WORDS = st.sampled_from([*NUMBER_WORDS, "ve", "saat", "ALTI", "BEŞ"])


@given(st.lists(WORDS, min_size=1, max_size=12), st.data())
def test_offsets_stay_in_bounds(words: list[str], data: st.DataObject) -> None:
    raw = " ".join(words)
    normalized = normalize_numbers(raw)
    start = data.draw(st.integers(min_value=0, max_value=len(normalized.text)))
    end = data.draw(st.integers(min_value=start, max_value=len(normalized.text)))

    raw_start, raw_end = normalized.to_raw(start, end)

    assert 0 <= raw_start <= raw_end <= len(raw)
    for replacement in normalized.replacements:
        assert 0 <= replacement.raw_start < replacement.raw_end <= len(raw)
        parts = tr_casefold(raw[replacement.raw_start : replacement.raw_end]).split()
        assert parts
        assert all(part in NUMBER_WORDS for part in parts)


def test_repr_hides_text() -> None:
    normalized = normalize_numbers(f"{MARKER} beş")

    assert "SENTETIK" not in repr(normalized)
    assert "beş" not in repr(normalized)
