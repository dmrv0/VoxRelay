"""English masking end to end: generated calls with planted fictional PII leak nothing (pure).

`tests/pii_gen_en.py` plants names, phones, cards, e-mails, SSNs, NI numbers, postcodes,
addresses and dates of birth, written and spoken, between booking phrases and filler sentences.
The deep profile (`--hypothesis-profile=voxrelay-deep --hypothesis-seed=N`) raises the count.
Also the fixed fictional calls of `scripts/make_tts_calls.py`.
"""

import re

import pytest
from hypothesis import given

from scripts.make_tts_calls import CALLS
from tests.pii_gen_en import EnglishCall, Planted, english_call, leaks
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.masker import mask_text, verify_masked

YEAR = 2027


def _mask(text: str, names: tuple[str, ...] | list[str]) -> str:
    return mask_text(text, names, pack=ENGLISH, reference_year=YEAR).text


def _leaked(planted: tuple[Planted, ...], masked: str) -> list[tuple[str, list[str]]]:
    return [(item.kind, found) for item in planted if (found := leaks(item, masked))]


@given(english_call())
def test_no_planted_value_survives_in_any_form(call: EnglishCall) -> None:
    masked = _mask(call.text, call.names)

    assert _leaked(call.planted, masked) == []


@given(english_call())
def test_the_masked_call_passes_the_residue_check(call: EnglishCall) -> None:
    verify_masked(_mask(call.text, call.names), YEAR, pack=ENGLISH)


@given(english_call())
def test_masking_is_idempotent(call: EnglishCall) -> None:
    masked = _mask(call.text, call.names)

    assert _mask(masked, call.names) == masked


@given(english_call())
def test_every_booking_phrase_survives_verbatim(call: EnglishCall) -> None:
    masked = _mask(call.text, call.names)

    for phrase in call.bookings:
        assert phrase in masked


# ---------------------------------------------------------------------------------------------
# the fixed fictional calls of `scripts/make_tts_calls.py`

LLM_NAMES = ["Oliver Brandt", "Megan", "Priya Nandakumar", "Will Hartley"]
PLANTED_VALUES = (
    "Oliver",
    "Brandt",
    "two one two, five five five, oh one four seven",
    "oliver dot brandt at example dot com",
    "Megan",
    "Four one one one, one one one one, one one one one, one one one one",
    "oh seven seven double oh, nine double oh one two three",
    "Priya",
    "Nandakumar",
    "Q Q one two three four five six C",
    "S W one A, one A A",
    "42 Larchmont Road",
    "Larchmont",
    "Hartley",
    "H A R T L E Y",
    "one two three, four five, six seven eight nine",
)
KEPT_PHRASES = (
    "Tuesday at four",
    "next Tuesday at four pm",
    "Friday at half past two",
    "the day after tomorrow in the afternoon",
    "I will check",
)
WORD_RE = re.compile(r"[^\W\d_]+")


def _call_texts() -> list[str]:
    return [" ".join(turn.text for turn in call.turns) for call in CALLS]


def _joined_masked(names: list[str]) -> str:
    masked = [_mask(text, names) for text in _call_texts()]
    for text in masked:
        verify_masked(text, YEAR, pack=ENGLISH)
    return "\n".join(masked)


@pytest.mark.parametrize("names", [LLM_NAMES, []], ids=["llm-names", "patterns-only"])
def test_the_tts_calls_leak_no_planted_value(names: list[str]) -> None:
    masked = _joined_masked(names)
    words = set(WORD_RE.findall(masked))

    for value in PLANTED_VALUES:
        assert value not in masked
        assert value.lower() not in masked.lower()
    assert {"Oliver", "Brandt", "Megan", "Priya", "Nandakumar", "Will", "Hartley"} & words == set()


@pytest.mark.parametrize("names", [LLM_NAMES, []], ids=["llm-names", "patterns-only"])
def test_the_tts_calls_keep_their_bookings_and_the_modal_will(names: list[str]) -> None:
    masked = _joined_masked(names)

    for phrase in KEPT_PHRASES:
        assert phrase in masked
    assert "It's [NAME] [NAME]" in masked
    assert "Mr [NAME]. I will check" in masked


def test_the_tts_calls_cover_every_call() -> None:
    assert len(_call_texts()) == len(CALLS) >= 4  # noqa: PLR2004
