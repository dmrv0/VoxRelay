"""Task 4.4 (M6, L13): Unicode, whitespace and spelling variants of the same PII.

Everything goes through the real path (`source_text` then `mask_source`), because NFC is applied
per segment there and raw offsets must index the NFC text. Numbers are synthetic.
"""

import unicodedata
from dataclasses import dataclass

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.pii_gen import (
    ascii_fold,
    group_sizes,
    pair_words,
    phone_digits,
    split_digits,
    tckn_digits,
    tr_upper,
)
from voxrelay.pii.lang.tr.detect import scan_numbers
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import MaskedTranscript, mask_source, verify_masked
from voxrelay.pii.model import Detector, PiiType
from voxrelay.stt.clean import SourceText, source_text
from voxrelay.stt.model import Segment, Transcript

ZEROS = (0x30, 0xFF10, 0x0660, 0x06F0, 0x0966, 0x09E6)
WHITESPACE = (" ", "\u00a0", "\u202f", "\t", "\n", "\u2009", "\u3000")
ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\ufeff")
SUFFIX = " tamam, görüşürüz."
PAIR = 2
PHONE = "05321234567"
PHONE_WORDS = "sıfır beş yüz otuz iki yüz yirmi üç kırk beş altmış yedi"


def pipeline(text: str) -> tuple[SourceText, MaskedTranscript]:
    transcript = Transcript(
        text=text,
        segments=(Segment(start_s=0.0, end_s=3.0, text=text),),
        language="tr",
        duration_s=3.0,
    )
    source = source_text(transcript, language="tr")
    return source, mask_source(source, [], pack=TURKISH)


def in_script(digits: str, zero: int) -> str:
    return "".join(chr(zero + int(char)) for char in digits)


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


@dataclass(frozen=True)
class Variant:
    text: str
    number: str
    expected: str
    digits: str
    kind: PiiType


def _spoken(part: str, *, joined: bool, ascii_words: bool) -> str:
    """Two-digit groups as Turkish words (optionally glued or ASCII-folded); others as digits."""
    if len(part) != PAIR:
        return part
    words = pair_words(part)
    words = words.replace(" ", "") if joined else words
    return ascii_fold(words) if ascii_words else words


@st.composite
def variants(draw: st.DrawFn) -> Variant:
    kind = draw(st.sampled_from((PiiType.PHONE, PiiType.TCKN)))
    digits = draw(phone_digits() if kind is PiiType.PHONE else tckn_digits())
    keyword = "telefonum" if kind is PiiType.PHONE else "TC kimlik numaram"
    parts = split_digits(digits, draw(group_sizes(len(digits), 2, 5)))
    upper_all = draw(st.booleans())
    ascii_words = draw(st.booleans()) and not upper_all
    joined = draw(st.booleans())
    nfd = draw(st.booleans())
    if draw(st.sampled_from(("digits", "words"))) == "digits":
        zero = draw(st.sampled_from(ZEROS))
        seps = [draw(st.sampled_from(WHITESPACE)) for _ in parts[1:]]
        groups = [in_script(part, zero) for part in parts]
        if draw(st.booleans()):
            index = draw(st.integers(min_value=0, max_value=len(groups) - 1))
            where = draw(st.integers(min_value=1, max_value=len(groups[index]) - 1))
            joiner = draw(st.sampled_from(ZERO_WIDTH))
            groups[index] = groups[index][:where] + joiner + groups[index][where:]
    else:
        seps = [" "] * (len(parts) - 1)
        groups = [_spoken(part, joined=joined, ascii_words=ascii_words) for part in parts]
    number = groups[0] + "".join(sep + group for sep, group in zip(seps, groups[1:], strict=True))
    shown = tr_upper(number) if upper_all else number
    head = tr_upper(keyword) if upper_all else keyword
    tail = tr_upper(SUFFIX) if upper_all else SUFFIX
    placeholder = f"[{kind.value}]"
    text = f"{head} {shown}{tail}"
    return Variant(
        unicodedata.normalize("NFD", text) if nfd else text,
        nfc(shown),
        nfc(f"{head} {placeholder}{tail}"),
        digits,
        kind,
    )


@given(variants())
def test_same_pii_is_found_in_every_variant(variant: Variant) -> None:
    source, masked = pipeline(variant.text)

    assert masked.text == variant.expected
    (entity,) = masked.entities
    assert entity.type is variant.kind
    assert source.text[entity.raw_start : entity.raw_end] == variant.number
    assert unicodedata.is_normalized("NFC", source.text)
    verify_masked(masked.text, pack=TURKISH)


def _transforms() -> dict[str, str]:
    groups = ("0532", "123", "45", "67")
    return {
        "nbsp": "\u00a0".join(groups),
        "narrow-nbsp": "\u202f".join(groups),
        "tab": "\t".join(groups),
        "newline": "\n".join(groups),
        "fullwidth": " ".join(in_script(g, 0xFF10) for g in groups),
        "arabic-indic": " ".join(in_script(g, 0x0660) for g in groups),
        "persian": " ".join(in_script(g, 0x06F0) for g in groups),
        "devanagari": " ".join(in_script(g, 0x0966) for g in groups),
        "zero-width-inside": "05\u200b32 12\u200c3 4\u200d5 6\ufeff7",
        "nfd-words": unicodedata.normalize("NFD", PHONE_WORDS),
        "upper-words": tr_upper(PHONE_WORDS),
        "ascii-words": ascii_fold(PHONE_WORDS),
        "joined-words": "sıfırbeşyüzotuziki yüzyirmiüç kırkbeş altmışyedi",
        "joined-ascii-words": "sifirbesyuzotuziki yuzyirmiuc kirkbes altmisyedi",
    }


@pytest.mark.parametrize("name", list(_transforms()))
def test_phone_variants_are_masked_with_exact_offsets(name: str) -> None:
    number = _transforms()[name]

    source, masked = pipeline(f"telefonum {number} tamam")

    assert masked.text == "telefonum [PHONE] tamam"
    (entity,) = masked.entities
    assert (entity.type, entity.detector) == (PiiType.PHONE, Detector.REGEX)
    assert source.text[entity.raw_start : entity.raw_end] == nfc(number)


def test_leftover_digits_are_ascii_whatever_the_script() -> None:
    fullwidth = in_script("1234567890", 0xFF10)

    scan = scan_numbers(fullwidth)

    (leftover,) = scan.leftovers
    assert leftover.digits == "1234567890"
    assert (leftover.start, leftover.end) == (0, 10)


def test_no_three_original_digits_survive_a_mixed_script_number() -> None:
    mixed = (
        in_script("0532", 0x660) + " " + "123" + "\u00a0" + in_script("45", 0xFF10) + "\n" + "67"
    )

    _, masked = pipeline(f"numaram {mixed} tamam")

    assert not any(char.isdecimal() for char in masked.text)


# ---------------------------------------------------------------------------------------------
# NFC per segment, zero-width-only segments


def _transcript(*texts: str) -> Transcript:
    segments = tuple(
        Segment(start_s=float(i), end_s=float(i) + 1.0, text=text) for i, text in enumerate(texts)
    )
    return Transcript(text=" ".join(texts), segments=segments, language="tr", duration_s=10.0)


def test_source_text_is_nfc_and_offsets_index_it() -> None:
    first = unicodedata.normalize("NFD", "Şişe görüşü")
    second = unicodedata.normalize("NFD", "İyi çalışma")
    assert first != nfc(first)

    source = source_text(_transcript(first, second), language="tr")

    assert source.text == nfc(first) + " " + nfc(second)
    texts = [source.text[seg.char_start : seg.char_end] for seg in source.segments]
    assert texts == [nfc(first), nfc(second)]


@pytest.mark.parametrize(
    "zero_width", ["\u200b", "\u200c\u200d", "\ufeff", "\u200b\u200c\u200d\ufeff"]
)
def test_zero_width_only_segments_are_dropped(zero_width: str) -> None:
    source = source_text(_transcript("merhaba", zero_width, "tamam"), language="tr")

    assert source.text == "merhaba tamam"
    assert [(s.char_start, s.char_end) for s in source.segments] == [(0, 7), (8, 13)]


def test_a_transcript_of_zero_width_characters_only_is_empty() -> None:
    source = source_text(_transcript("\u200b", "\ufeff\u200d"), language="tr")

    assert source.text == ""
    assert source.segments == ()
