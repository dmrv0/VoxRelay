"""English pack: number words to digits and the offset map (`voxrelay.pii.lang.en.numbers`, pure).

Synthetic strings only (fictional `555-01xx` numbers, the test card `4111 ...`).
"""

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.lang.en.numbers import NUMBER_WORDS, is_number_word, normalize_numbers
from voxrelay.pii.text import en_casefold

MARKER = "SYNTHETICMARKERQX"
_UNITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_TEENS = (
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_TENS = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _norm(text: str) -> str:
    return normalize_numbers(text).text


def test_number_words_table() -> None:
    expected = {word: value for value, word in enumerate(_UNITS)}
    expected.update({word: 10 + value for value, word in enumerate(_TEENS)})
    expected.update({word: 20 + 10 * value for value, word in enumerate(_TENS)})
    expected.update({"nought": 0, "hundred": 100, "thousand": 1000, "million": 1_000_000})

    assert dict(NUMBER_WORDS) == expected


# ---------------------------------------------------------------------------------------------
# groups and amounts


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("seven", "7"),
        ("fifteen", "15"),
        ("ninety", "90"),
        ("twenty-three", "23"),
        ("twenty three", "23"),
        ("Twenty-Three", "23"),
        ("hundred", "100"),
        ("a hundred", "100"),
        ("A Thousand", "1000"),
        ("an hundred", "100"),
        ("five hundred", "500"),
        ("five hundred twenty three", "523"),
        ("five hundred and twenty-three", "523"),
        ("two hundred and fifty", "250"),
        ("one hundred one", "101"),
        ("twelve thousand five hundred", "12500"),
        ("twelve thousand and five", "12005"),
        ("two thousand twenty six", "2026"),
        ("one thousand fifteen", "1015"),
        ("fifteen hundred", "1500"),
        ("twenty three hundred", "2300"),
        ("two million", "2000000"),
        ("three million four hundred thousand", "3400000"),
        ("a million and one", "1000001"),
        ("thousand thousand", "1000 1000"),
        ("hundred hundred", "100 100"),
        ("million million", "1000000 1000000"),
        ("two thousand million", "2000 1000000"),
        ("five hundred three twenty", "500 3 20"),
        ("zero", "0"),
        ("nought", "0"),
        ("zero zero", "0 0"),
        ("five five five", "5 5 5"),
        ("nine one seven", "9 1 7"),
        ("fifteen five", "15 5"),
        ("twenty thirty", "20 30"),
        ("five twenty", "5 20"),
        ("twenty fifteen", "20 15"),
        ("five fifteen", "5 15"),
        ("nineteen eighty five", "19 85"),
        ("twenty twenty-six", "20 26"),
        ("five five hundred", "5 500"),
        ("one eight hundred five five five", "1 800 5 5 5"),
        ("eight hundred twenty two two", "800 22 2"),
        ("eight hundred double five", "800 55"),
        ("eight hundred oh two", "800 0 2"),
        ("nineteen hundred eighty five", "1985"),
        ("five hundred and five five five", "505 5 5"),
    ],
)
def test_compound_numbers(text: str, expected: str) -> None:
    assert _norm(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("twenty a hundred", "20 100"),
        ("and five", "and 5"),
        ("five and six", "5 and 6"),
        ("five hundred and", "500 and"),
        ("five hundred and so", "500 and so"),
        ("five hundred and hundred", "500 and 100"),
        ("twenty and five", "20 and 5"),
        ("a dog", "a dog"),
        ("a, hundred", "a, 100"),
    ],
)
def test_and_and_a_only_join_after_or_before_a_scale_word(text: str, expected: str) -> None:
    assert _norm(text) == expected


def test_a_non_space_separator_closes_a_group() -> None:
    assert _norm("thirty, two") == "30, 2"
    assert _norm("twenty - three") == "20 - 3"
    assert _norm("five-five-five") == "5-5-5"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("12 thousand", "12000"),
        ("12 thousand 500", "12500"),
        ("12 thousand and 500", "12500"),
        ("5 hundred", "500"),
        ("5 hundred 20", "500 20"),
        ("2 million", "2000000"),
        ("1.5 million", "1.5 1000000"),
        ("12 thousanders", "12 thousanders"),
        ("12 thousand 5:30", "12000 5:30"),
    ],
)
def test_digit_amounts(text: str, expected: str) -> None:
    assert _norm(text) == expected


@pytest.mark.parametrize("word", ["fifth", "tenths", "someone", "often", "twentyish", "nineties"])
def test_inflected_and_embedded_words_untouched(word: str) -> None:
    assert _norm(word) == word


# ---------------------------------------------------------------------------------------------
# oh, o and o'clock


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("five oh two", "5 0 2"),
        ("five o two", "5 0 2"),
        ("oh two", "0 2"),
        ("five oh", "5 0"),
        ("oh oh seven", "0 0 7"),
        ("5 oh 2", "5 0 2"),
        ("seven-oh-one", "7-0-1"),
        ("Oh, okay", "Oh, okay"),
        ("oh no", "oh no"),
        ("Oh, five", "Oh, 5"),
        ("oh oh", "oh oh"),
        ("five o'clock", "5 o'clock"),
        ("five o\u2019clock", "5 o\u2019clock"),
        ("five o clock", "5 o clock"),
        ("five oh clock", "5 oh clock"),
        ("j o h n", "j o h n"),
        ("o", "o"),
    ],
)
def test_oh_is_zero_only_next_to_a_number(text: str, expected: str) -> None:
    assert _norm(text) == expected


# ---------------------------------------------------------------------------------------------
# double and triple


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("double seven", "77"),
        ("triple five", "555"),
        ("Double Oh", "00"),
        ("double oh seven", "00 7"),
        ("double zero", "00"),
        ("oh seven seven double oh nine double oh one two three", "0 7 7 00 9 00 1 2 3"),
        ("double 7", "77"),
        ("triple 0", "000"),
        ("double 77", "double 77"),
        ("double trouble", "double trouble"),
        ("double", "double"),
        ("double twenty", "double 20"),
        ("double, five", "double, 5"),
        ("five double five", "5 55"),
        ("double five five", "55 5"),
        ("double five hundred", "55 100"),
        ("double 5 hundred", "double 500"),
    ],
)
def test_double_and_triple(text: str, expected: str) -> None:
    assert _norm(text) == expected


def test_dictated_phones() -> None:
    assert _norm("two one two five five five oh one four seven") == "2 1 2 5 5 5 0 1 4 7"
    assert _norm("oh seven seven double oh, nine double oh, one two three") == (
        "0 7 7 00, 9 00, 1 2 3"
    )
    assert _norm("four one one one, one one one one") == "4 1 1 1, 1 1 1 1"


def test_is_number_word() -> None:
    assert is_number_word("SEVEN")
    assert is_number_word("thousand")
    assert is_number_word("nought")
    assert not is_number_word("oh")
    assert not is_number_word("o")
    assert not is_number_word("double")
    assert not is_number_word("twenty-three")
    assert not is_number_word("fifth")


def test_words_false_only_folds_unicode() -> None:
    normalized = normalize_numbers("five\u00a0oh \u0663", words=False)

    assert normalized.text == "five oh 3"


def test_unicode_variants_are_folded_with_the_words() -> None:
    assert _norm("five\u00a0oh\u2003two \u0661\u0662") == "5 0 2 12"
    assert _norm("fi\u200bve five") == "5 5"


def test_to_raw_maps_back() -> None:
    raw = "number twenty-three oh"
    normalized = normalize_numbers(raw)

    assert normalized.text == "number 23 0"
    assert normalized.to_raw(7, 9) == (7, 19)
    assert normalized.to_raw(10, 11) == (20, 22)
    assert normalized.to_raw(0, 6) == (0, 6)
    with pytest.raises(ValueError, match="invalid range"):
        normalized.to_raw(0, 99)


def test_repr_hides_text() -> None:
    normalized = normalize_numbers(f"{MARKER} five")

    assert MARKER not in repr(normalized)
    assert "five" not in repr(normalized)


def test_a_long_text_is_linear() -> None:
    text = "five oh double two " * 20_000

    assert _norm(text) == "5 0 22 " * 20_000


# ---------------------------------------------------------------------------------------------
# properties


def _spoken(digits: str, choices: list[int]) -> str:
    """A spoken rendering of `digits` (choices pick the forms) that must normalize to them."""
    parts: list[str] = []
    index = 0
    comma = False
    pick = iter(choices)
    while index < len(digits):
        piece, width, closes = _chunk(digits, index, next(pick, 0), comma=comma)
        parts.append(piece)
        index += width
        comma = closes
        parts.append(", " if closes else " ")
    return "".join(parts).rstrip(", ")


def _chunk(digits: str, index: int, choice: int, *, comma: bool) -> tuple[str, int, bool]:
    """`(words, digits used, needs a comma after)` for the digits at `index`."""
    here = digits[index]
    pair = digits[index : index + 2]
    mode = choice % 4
    if mode == 1 and len(pair) == 2 and pair[0] == here == pair[1]:  # noqa: PLR2004
        return f"double {_UNITS[int(here)]}", 2, False
    if mode == 2 and len(pair) == 2 and pair[0] != "0":  # noqa: PLR2004
        return _pair(pair)
    if here == "0" and not comma and digits.strip("0") and choice % 3:
        return ("oh" if choice % 2 else "o"), 1, False
    return _UNITS[int(here)], 1, False


def _pair(pair: str) -> tuple[str, int, bool]:
    tens, unit = int(pair[0]), int(pair[1])
    if tens == 1:
        return _TEENS[unit], 2, False
    if unit == 0:
        return _TENS[tens - 2], 2, True  # a following unit would join it
    return f"{_TENS[tens - 2]}-{_UNITS[unit]}", 2, False


@given(st.text(alphabet="0123456789", min_size=1, max_size=19), st.lists(st.integers(0, 11)))
def test_spoken_digit_strings_normalize_to_their_digits(digits: str, choices: list[int]) -> None:
    raw = _spoken(digits, choices)

    normalized = normalize_numbers(raw)

    assert re.sub(r"\D", "", normalized.text) == digits
    assert re.fullmatch(r"[0-9, ]+", normalized.text)


_VOCAB = frozenset(
    [*_UNITS, *_TEENS, *_TENS, "hundred", "thousand", "oh", "o", "double", "a", "and"]
)
_WORDS = st.sampled_from([*_VOCAB, "okay", "Oh,", "FIVE", "o'clock", "12", "7", "-"])


@given(st.lists(_WORDS, min_size=1, max_size=14), st.data())
def test_offsets_stay_in_bounds(words: list[str], data: st.DataObject) -> None:
    raw = " ".join(words)
    normalized = normalize_numbers(raw)
    start = data.draw(st.integers(min_value=0, max_value=len(normalized.text)))
    end = data.draw(st.integers(min_value=start, max_value=len(normalized.text)))

    raw_start, raw_end = normalized.to_raw(start, end)

    assert 0 <= raw_start <= raw_end <= len(raw)
    for rep in normalized.replacements:
        assert 0 <= rep.raw_start < rep.raw_end <= len(raw)
        parts = re.split(r"[\s-]+", en_casefold(raw[rep.raw_start : rep.raw_end]))
        assert all(part in _VOCAB or part.isdigit() for part in parts)
        assert normalized.text[rep.norm_start : rep.norm_end].isdigit()


@given(st.text(alphabet="xyzqk .,'", max_size=30), st.data())
def test_identity_without_number_words(raw: str, data: st.DataObject) -> None:
    normalized = normalize_numbers(raw)
    start = data.draw(st.integers(min_value=0, max_value=len(raw)))
    end = data.draw(st.integers(min_value=start, max_value=len(raw)))

    assert normalized.text == raw
    assert normalized.replacements == ()
    assert normalized.to_raw(start, end) == (start, end)
