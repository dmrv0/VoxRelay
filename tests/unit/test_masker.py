"""Task 4.2: context rule, masker composition, segment projection and chunking (pure)."""

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.mask_data import (
    EXPECTED_ENTITIES,
    MASKED_SEG1,
    MASKED_SEG2,
    PLANTED,
    SEG1,
    SEG2,
    SYNTH,
    SYNTH_MASKED,
)
from tests.support import imported_roots
from voxrelay.pii import masker
from voxrelay.pii.lang.tr.context import CONTEXT_MIN_DIGITS
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import (
    MAX_CHUNK_CHARS,
    MaskIncomplete,
    apply_masks,
    chunk_text,
    deterministic_spans,
    mask_source,
    mask_text,
    premask_for_llm,
    verify_masked,
)
from voxrelay.pii.model import Detector, PiiType, Span, placeholder
from voxrelay.stt.clean import SourceSegment, SourceText

PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}
MARKER = "SENTETIKMARKERQX"
TIMINGS = ((0.0, 5.0), (5.0, 10.0))


def _synth_source() -> SourceText:
    split = len(SEG1)
    return SourceText(
        text=SEG1 + " " + SEG2,
        segments=(
            SourceSegment(TIMINGS[0][0], TIMINGS[0][1], 0, split),
            SourceSegment(TIMINGS[1][0], TIMINGS[1][1], split + 1, len(SYNTH)),
        ),
        dropped=0,
    )


def test_constants() -> None:
    # Task 4.4 (M8): 7+ digits after a keyword; the window is counted in tokens, not characters.
    assert int(CONTEXT_MIN_DIGITS) == 7  # noqa: PLR2004
    assert MAX_CHUNK_CHARS == 6000  # noqa: PLR2004


def test_fixture_is_consistent() -> None:
    assert SEG1 + " " + SEG2 == SYNTH
    assert MASKED_SEG1 + MASKED_SEG2 == SYNTH_MASKED


def test_mask_text_full_fixture() -> None:
    masked = mask_text(SYNTH, ["Zeynep Kaya"], pack=TURKISH)

    assert masked.text == SYNTH_MASKED
    assert [(e.type.value, e.detector.value) for e in masked.entities] == list(EXPECTED_ENTITIES)


def test_entity_offsets_round_trip() -> None:
    masked = mask_text(SYNTH, ["Zeynep Kaya"], pack=TURKISH)

    assert len(masked.entities) == len(PLANTED)
    for entity, (value, expected) in zip(masked.entities, PLANTED, strict=True):
        assert masked.text[entity.masked_start : entity.masked_end] == placeholder(entity.type)
        assert masked.text[entity.masked_start : entity.masked_end] == expected
        assert SYNTH[entity.raw_start : entity.raw_end] == value


def test_llm_only_name_gets_llm_detector() -> None:
    masked = mask_text("Dosyayı Lale'ye ilettim.", ["Lale"], pack=TURKISH)

    assert masked.text == "Dosyayı [NAME]'ye ilettim."
    assert [(e.type, e.detector) for e in masked.entities] == [(PiiType.NAME, Detector.LLM)]


def test_mask_text_without_names_or_pii_is_unchanged() -> None:
    masked = mask_text("Yarın görüşürüz.", pack=TURKISH)

    assert masked.text == "Yarın görüşürüz."
    assert masked.entities == ()


@pytest.mark.parametrize(
    "text",
    [
        "kimlik numaram 10000000145",
        "kartım 4111 1111 1111 1112",
        "hesabım 33 0006 1005 1978 6457 8413 26",
        "kimliğim 1234567890",
        "telefon 2123456789",
        "TC 10000000145",
    ],
)
def test_context_rule_masks_failed_checksums_near_keywords(text: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text.endswith("[NUMBER]")
    assert not re.search(r"\d{4}", masked.text)
    (entity,) = masked.entities
    assert (entity.type, entity.detector) == (PiiType.NUMBER, Detector.CONTEXT)


def test_context_rule_keyword_after_the_number() -> None:
    masked = mask_text("10000000145 benim kimlik numaram", pack=TURKISH)

    assert masked.text == "[NUMBER] benim kimlik numaram"


FAR_FILLER = " ".join(["dolor"] * 40)  # Task 4.4 (M8): well beyond a token window


@pytest.mark.parametrize(
    "text",
    [
        "10000000145",
        f"numara {FAR_FILLER} 10000000145",
        "sipariş numarası 48213",
    ],
)
def test_context_rule_near_misses(text: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == text
    assert masked.entities == ()


def test_times_dates_amounts_left_intact() -> None:
    text = (
        "Salı saat 14:30'da, 05.03.2027 tarihinde 1.500 TL, sipariş numarası 48213, "
        "saat üçte, on kişi"
    )

    masked = mask_text(text, pack=TURKISH)

    assert masked.text == text
    assert masked.entities == ()


def test_premask_for_llm() -> None:
    pre = premask_for_llm(SYNTH, pack=TURKISH)

    for token in ("[TCKN]", "[PHONE]", "[EMAIL]", "[IBAN]", "[CARD]"):
        assert token in pre
    assert "Zeynep Kaya" in pre
    assert not re.search(r"\d{4,}", pre)
    assert "[NAME]" not in pre


def test_deterministic_spans_are_the_numbers_and_the_email() -> None:
    spans = deterministic_spans(SYNTH, pack=TURKISH)

    assert [(s.type.value, s.detector.value) for s in spans] == list(EXPECTED_ENTITIES[2:])


def test_mask_source_projects_segments() -> None:
    masked = mask_source(_synth_source(), ["Zeynep Kaya"], pack=TURKISH)

    assert masked.text == SYNTH_MASKED
    assert [segment.text for segment in masked.segments] == [MASKED_SEG1, MASKED_SEG2]
    assert masked.segments_json() == [
        {"start_s": TIMINGS[0][0], "end_s": TIMINGS[0][1], "text": MASKED_SEG1},
        {"start_s": TIMINGS[1][0], "end_s": TIMINGS[1][1], "text": MASKED_SEG2},
    ]
    assert "".join(segment.text for segment in masked.segments) == SYNTH_MASKED
    assert [(e.type.value, e.detector.value) for e in masked.entities] == list(EXPECTED_ENTITIES)


def test_mask_source_without_entities_keeps_segments() -> None:
    source = SourceText(
        "bir iki",
        (SourceSegment(0.0, 1.0, 0, 3), SourceSegment(1.0, 2.0, 4, 7)),
        0,
    )

    masked = mask_source(source, [], pack=TURKISH)

    assert [segment.text for segment in masked.segments] == ["bir", "iki"]
    assert masked.entities == ()


def test_mask_source_empty() -> None:
    masked = mask_source(SourceText("", (), 0), [], pack=TURKISH)

    assert (masked.text, masked.segments, masked.entities) == ("", (), ())
    assert masked.segments_json() == []


def test_apply_masks_basic() -> None:
    masked = apply_masks("ab 123 cd", [Span(3, 6, PiiType.NUMBER, Detector.CONTEXT)])

    assert masked.text == "ab [NUMBER] cd"
    (entity,) = masked.entities
    assert (entity.raw_start, entity.raw_end) == (3, 6)
    assert (entity.masked_start, entity.masked_end) == (3, 11)


def test_apply_masks_rejects_overlaps_and_overruns() -> None:
    text = f"{MARKER} 0123456789"
    overlapping = [
        Span(0, 10, PiiType.NAME, Detector.PATTERN),
        Span(5, 12, PiiType.PHONE, Detector.REGEX),
    ]
    past_end = [Span(5, len(text) + 1, PiiType.PHONE, Detector.REGEX)]

    for spans in (overlapping, past_end):
        with pytest.raises(ValueError, match="overlapping spans") as excinfo:
            apply_masks(text, spans)
        assert MARKER not in str(excinfo.value)
        assert "0123" not in str(excinfo.value)


def test_verify_masked() -> None:
    verify_masked(SYNTH_MASKED, pack=TURKISH)
    with pytest.raises(MaskIncomplete) as excinfo:
        verify_masked("tel 0532 123 45 67", pack=TURKISH)
    assert str(excinfo.value) == "mask_incomplete"


FRAGMENTS = [
    "Benim adım Zeynep Kaya",
    "TC 10000000146",
    "tel 0532 123 45 67",
    "zeynep.kaya@example.com",
    "kart 4111 1111 1111 1111",
    "IBAN TR33 0006 1005 1978 6457 8413 26",
    "kimlik numaram 10000000145",
    "Salı saat üçte",
    "on kişi",
    "teşekkürler",
    "ve",
]
SEPARATORS = [" ", ", ", ". ", " - "]


@given(st.lists(st.tuples(st.sampled_from(FRAGMENTS), st.sampled_from(SEPARATORS)), max_size=6))
def test_masking_is_stable(parts: list[tuple[str, str]]) -> None:
    text = "".join(fragment + separator for fragment, separator in parts)

    masked = mask_text(text, pack=TURKISH).text

    assert deterministic_spans(masked, pack=TURKISH) == ()
    assert mask_text(masked, pack=TURKISH).text == masked


def test_chunk_text() -> None:
    # Task 4.4 (L12): consecutive chunks overlap, so only coverage and the size cap are pinned.
    pieces = chunk_text("bir iki üç", 7)
    assert all(0 < len(piece) <= 7 for piece in pieces)  # noqa: PLR2004
    assert any("üç" in piece for piece in pieces)
    assert chunk_text("", 10) == ()
    with pytest.raises(ValueError, match="max_chars"):
        chunk_text("a", 0)


def test_chunk_text_drops_empty_pieces_and_strips() -> None:
    assert chunk_text("   ", 5) == ()
    pieces = chunk_text("a  b", 3)
    assert all(piece == piece.strip() and piece for piece in pieces)
    assert {word for piece in pieces for word in piece.split()} == {"a", "b"}


@given(st.text(alphabet="abç ", max_size=200), st.integers(min_value=1, max_value=20))
def test_chunk_pieces_fit(text: str, max_chars: int) -> None:
    pieces = chunk_text(text, max_chars)

    assert all(0 < len(piece) <= max_chars for piece in pieces)
    for word in text.split():
        if len(word) <= max_chars:
            assert any(word in piece.split() for piece in pieces)


def test_masked_reprs_hide_text() -> None:
    masked = mask_text(f"Benim adım {MARKER}", pack=TURKISH)
    transcript = mask_source(
        SourceText(f"merhaba {MARKER}", (SourceSegment(0.0, 1.0, 0, 8 + len(MARKER)),), 0),
        [],
        pack=TURKISH,
    )

    assert "SENTETIK" not in repr(masked)
    assert "SENTETIK" not in repr(transcript)
    assert "SENTETIK" not in repr(transcript.segments)


def test_masker_modules_are_pure() -> None:
    assert not (imported_roots(masker) & PURE_FORBIDDEN)
