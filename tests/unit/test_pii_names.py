"""Task 4.2: pattern names, LLM-name filtering and name occurrences (pure)."""

import pytest

from tests.support import imported_roots
from voxrelay.pii.lang.tr import names
from voxrelay.pii.lang.tr.names import (
    HONORIFICS,
    NOT_NAMES,
    find_patterns,
    name_spans,
    pattern_names,
    usable_names,
)
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import mask_text
from voxrelay.pii.model import Detector, PiiType, Span

PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}


def test_constants() -> None:
    assert (
        frozenset({"bey", "hanım", "beyefendi", "hanımefendi", "bay", "bayan", "sayın"})
        == HONORIFICS
    )
    for word in ("salı", "ocak", "bugün", "yarın", "bey", "hanım", "pazartesi", "aralık"):
        assert word in NOT_NAMES


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Benim adım Zeynep Kaya.", ("Zeynep", "Kaya")),
        # Task 4.4 (H3): `ben X` is a weak pattern, no longer part of `pattern_names`.
        ("Ben Deniz, nasıl yardımcı olabilirim?", ()),
        ("Kaya Bey'e ilettim", ("Kaya",)),
        ("Sayın Zeynep Kaya", ("Zeynep", "Kaya")),
        ("Zeynep Hanım", ("Zeynep",)),
        ("ben de", ()),
        ("adım adım", ()),
        ("Ben Salı gelebilirim", ()),
        ("Ben Ocak'ta", ()),
    ],
)
def test_pattern_names(text: str, expected: tuple[str, ...]) -> None:
    assert pattern_names(text) == expected


def test_ben_x_is_a_weak_hit_with_its_own_offsets() -> None:
    patterns = find_patterns("Ben Deniz, nasıl yardımcı olabilirim?")

    assert patterns.strong == ()
    ((hit),) = patterns.weak
    assert (hit.name, hit.start, hit.end) == ("Deniz", 4, 9)


def test_pattern_names_are_deduplicated_in_first_seen_order() -> None:
    text = "Benim adım Zeynep Kaya. Zeynep Hanım, ben ZEYNEP değil Kaya."

    assert pattern_names(text) == ("Zeynep", "Kaya")


def test_trigger_words_match_capitalised_or_not() -> None:
    assert pattern_names("Adım Lale") == ("Lale",)
    assert pattern_names("ismim Lale") == ("Lale",)
    assert pattern_names("benim ismim Lale") == ("Lale",)
    assert pattern_names("ben lale") == ()  # the name itself must be capitalised


def test_name_occurrences_casefold_and_suffix() -> None:
    masked = mask_text("Zeynep'in dosyası; ZEYNEP Hanım, zeynep.", ["Zeynep"], pack=TURKISH)

    assert masked.text == "[NAME]'in dosyası; [NAME] Hanım, [NAME]."


def test_curly_apostrophe_suffix_is_kept() -> None:
    curly = chr(0x2019)

    assert (
        mask_text(f"Lale{curly}ye ilettim", ["Lale"], pack=TURKISH).text
        == f"[NAME]{curly}ye ilettim"
    )


def test_dotted_capital_i_name_is_found_in_plain_text() -> None:
    (span,) = name_spans("bugün irem geldi", ["İrem"], Detector.LLM, exclude=())

    assert span == Span(6, 10, PiiType.NAME, Detector.LLM)


def test_name_found_in_upper_and_lower_case() -> None:
    spans = name_spans("IŞIK ve ışık", ["Işık"], Detector.LLM, exclude=())

    assert [(span.start, span.end) for span in spans] == [(0, 4), (8, 12)]


def test_name_not_inside_words() -> None:
    assert name_spans("Alişan kalite", ["Ali"], Detector.LLM, exclude=()) == ()
    assert name_spans("Ali'ye", ["Ali"], Detector.LLM, exclude=()) == (
        Span(0, 3, PiiType.NAME, Detector.LLM),
    )


def test_name_spans_longest_name_first_and_no_overlap() -> None:
    spans = name_spans("Zeynep Kaya", ["Zeynep", "Zeynep Kaya"], Detector.LLM, exclude=())

    assert spans == (Span(0, 11, PiiType.NAME, Detector.LLM),)


def test_name_spans_skip_excluded_ranges() -> None:
    exclude = (Span(5, 11, PiiType.EMAIL, Detector.REGEX),)

    spans = name_spans("Lale; Lale Lale", ["Lale"], Detector.LLM, exclude=exclude)

    assert [(span.start, span.end) for span in spans] == [(0, 4), (11, 15)]


def test_usable_names() -> None:
    candidates = [
        "Zeynep Kaya",
        " ",
        "Bey",
        "[PHONE]",
        "Z",
        "Ali2",
        "a@b",
        "x" * 70,
        "Hanım",
        "zeynep",
    ]

    assert usable_names(candidates) == ("Zeynep", "Kaya")


def test_usable_names_keeps_length_bounds() -> None:
    assert usable_names(["Al", "x" * 64]) == ("Al", "x" * 64)
    assert usable_names(["x" * 65]) == ()
    assert usable_names([]) == ()


def test_names_never_overlap_deterministic_spans() -> None:
    masked = mask_text("zeynep.kaya@example.com", ["Zeynep", "Kaya"], pack=TURKISH)

    assert masked.text == "[EMAIL]"
    assert [(entity.type, entity.detector) for entity in masked.entities] == [
        (PiiType.EMAIL, Detector.REGEX)
    ]


def test_names_module_is_pure() -> None:
    assert not (imported_roots(names) & PURE_FORBIDDEN)
