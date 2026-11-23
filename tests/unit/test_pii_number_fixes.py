"""Task 4.4 (H2, M8): numbers dictated in pieces, and the context rule's cut-offs.

Synthetic numbers only (computed here with the public checksum formulas), fictional fillers.
"""

import re
from dataclasses import dataclass

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.pii_gen import (
    group_sizes,
    phone_digits,
    render_group,
    split_digits,
    tckn_digits,
    tr_iban_digits,
)
from voxrelay.pii.lang.tr.context import CONTEXT_MIN_DIGITS
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.lang.tr.validators import phone_kind, tckn_valid, tr_iban_valid
from voxrelay.pii.masker import deterministic_spans, mask_text, verify_masked
from voxrelay.pii.model import PiiType

FILLER_GAPS = (
    " ",
    ", ",
    ". ",
    " ııı ",
    " eee ",
    " evet ",
    " tamam ",
    " yani ",
    ". Evet. ",
    " ııı eee ",
    ", yani, ",
    ". Tamam, evet. ",
    " evet tamam ",
)
TOKEN_BUDGET = 14
NUMBER_TYPES = {PiiType.PHONE, PiiType.TCKN, PiiType.IBAN, PiiType.CARD, PiiType.NUMBER}
SUFFIX = " tamam, görüşürüz."


@dataclass(frozen=True)
class Dictated:
    text: str
    pieces: tuple[str, ...]


def _repair(gaps: list[str], groups: list[str]) -> list[str]:
    """Blank the longest gaps until keyword-to-last-digit stays within the token budget."""
    gaps = list(gaps)
    while len("".join(g + p for g, p in zip(gaps, groups, strict=True)).split()) > TOKEN_BUDGET:
        longest = max(range(1, len(gaps)), key=lambda i: len(gaps[i].split()))
        if len(gaps[longest].split()) == 0:
            break
        gaps[longest] = " "
    return gaps


@st.composite
def dictated(draw: st.DrawFn) -> Dictated:
    kind = draw(st.sampled_from(("phone", "tckn", "iban")))
    if kind == "phone":
        digits = draw(phone_digits())
        keyword = draw(st.sampled_from(("telefonum", "telefon numaram", "cep numaram", "gsm")))
        sizes = draw(group_sizes(len(digits), 2, 5))
    elif kind == "tckn":
        digits = draw(tckn_digits())
        keyword = draw(st.sampled_from(("TC kimlik numaram", "kimlik numaram", "TC", "tc")))
        sizes = draw(group_sizes(len(digits), 2, 5))
    else:
        digits = draw(tr_iban_digits())
        keyword = draw(st.sampled_from(("IBAN", "iban numaram", "IBAN numaram")))
        sizes = draw(group_sizes(len(digits), 4, 8))
    parts = split_digits(digits, sizes)
    as_words = draw(st.lists(st.booleans(), min_size=len(parts), max_size=len(parts)))
    groups = [render_group(part, flag) for part, flag in zip(parts, as_words, strict=True)]
    gaps = [""] + [draw(st.sampled_from(FILLER_GAPS)) for _ in groups[1:]]
    gaps = _repair(gaps, groups)
    body = "".join(gap + group for gap, group in zip(gaps, groups, strict=True))
    prefix = f"{keyword} TR " if kind == "iban" else f"{keyword} "
    return Dictated(prefix + body + SUFFIX, tuple(groups))


@given(dictated())
def test_number_dictated_in_pieces_never_survives(case: Dictated) -> None:
    masked = mask_text(case.text, pack=TURKISH)

    for piece in case.pieces:
        # Builder fix: whole tokens only; the number word `on` is a substring of `telefonum`.
        assert re.search(rf"(?<!\w){re.escape(piece)}(?!\w)", masked.text) is None
    assert {entity.type for entity in masked.entities} & NUMBER_TYPES
    assert mask_text(masked.text, pack=TURKISH).text == masked.text
    verify_masked(masked.text, pack=TURKISH)


def test_generated_numbers_are_valid() -> None:
    @given(phone_digits(), tckn_digits(), tr_iban_digits())
    def check(phone: str, tckn: str, iban: str) -> None:
        assert phone_kind(phone) is not None
        assert tckn_valid(tckn)
        assert tr_iban_valid(iban)

    check()


def test_brief_example_dictated_in_pieces_with_fillers_and_a_sentence_break() -> None:
    text = "telefonum beş yüz otuz iki yüz on iki. Evet. Otuz dört elli altı"

    masked = mask_text(text, pack=TURKISH)

    assert masked.text.startswith("telefonum [")
    assert masked.text.count("[") == 1
    for leaked in ("beş", "yüz", "otuz", "Otuz", "elli", "iki", "altı"):
        assert leaked not in masked.text


def test_digits_split_by_fillers() -> None:
    masked = mask_text("telefonum 0532 ııı 123 eee 45 67 tamam", pack=TURKISH)

    assert masked.text.startswith("telefonum [")
    assert masked.text.endswith("] tamam")
    assert not any(char.isdigit() for char in masked.text)


def test_tckn_in_pieces_after_keyword() -> None:
    masked = mask_text("TC kimlik numaram 100 yani 000 evet 00146 tamam", pack=TURKISH)

    assert not any(char.isdigit() for char in masked.text)
    assert masked.text.endswith("tamam")


def test_small_numbers_far_from_a_keyword_or_below_the_threshold_are_untouched() -> None:
    text = "telefon ettim saat 14:30 civarı 2 kez, yarın Salı akşamı uygun mu diye sordum"

    assert mask_text(text, pack=TURKISH).text == text


# ---------------------------------------------------------------------------------------------
# M8: threshold 7+, window counted in tokens


def test_threshold_constant() -> None:
    assert int(CONTEXT_MIN_DIGITS) == 7  # noqa: PLR2004


@pytest.mark.parametrize(
    "text",
    [
        "telefonum 532123456",
        "telefon 5321234",
        "numara 1234567",
        "cep 12345678",
        "gsm 12345678",
        "tc 12345678",
        "kimlik 12345678",
        "iban 12345678",
        "kart 12345678",
        "sipariş numarası 4821337",
    ],
)
def test_seven_or_more_digits_after_a_keyword_are_masked(text: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text.endswith("[NUMBER]")
    assert not any(char.isdigit() for char in masked.text)
    (entity,) = masked.entities
    assert entity.type is PiiType.NUMBER


@pytest.mark.parametrize(
    "text",
    ["numara 123456", "kart 123456 gibi", "tc 12345", "sipariş numarası 48213", "telefon 5321"],
)
def test_fewer_than_seven_digits_stay(text: str) -> None:
    assert mask_text(text, pack=TURKISH).text == text


FILLER_TOKENS = "kesinlikle"


@pytest.mark.parametrize("tokens", [10, 12])
def test_keyword_then_a_long_filler_then_the_number_is_masked(tokens: int) -> None:
    filler = " ".join([FILLER_TOKENS] * tokens)
    assert len(filler) >= 100  # noqa: PLR2004
    text = f"telefon numaram {filler} 532123456"

    masked = mask_text(text, pack=TURKISH)

    assert masked.text.endswith("[NUMBER]")
    assert "532123456" not in masked.text


def test_number_then_keyword_after_a_long_filler_is_masked() -> None:
    filler = " ".join([FILLER_TOKENS] * 4)
    masked = mask_text(f"123456789 {filler} kimlik numaram", pack=TURKISH)

    assert masked.text.startswith("[NUMBER] ")


def test_a_number_far_beyond_the_token_window_is_left_alone() -> None:
    filler = " ".join(["dolor"] * 40)
    text = f"numara {filler} 10000000145"

    assert mask_text(text, pack=TURKISH).text == text
    assert deterministic_spans(text, pack=TURKISH) == ()
