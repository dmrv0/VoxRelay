"""Language packs: the registry, the Turkish pack's delegation and the shared normalizer (pure).

Synthetic strings only (fictional names, test numbers).
"""

import ast
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

from tests.support import imported_roots
from voxrelay.pii import lang, masker, normalize
from voxrelay.pii.lang import SUPPORTED, LanguagePack, UnsupportedLanguage, pack_for
from voxrelay.pii.lang.en import pack as en_pack
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.lang.tr import pack as tr_pack
from voxrelay.pii.lang.tr.names import find_patterns, name_spans, usable_names
from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.lang.tr.temporal import protected_in
from voxrelay.pii.model import Detector, PiiType, Span
from voxrelay.pii.normalize import Edit, normalize_with
from voxrelay.pii.text import ascii_fold

PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}
YEAR = 2027
PHONE_TEXT = "telefonum 0532 123 45 67, randevu yarın saat 14:30"


# ---------------------------------------------------------------------------------------------
# the registry


@pytest.mark.parametrize("language", ["tr", "TR", "Tr", "tr-TR", "TR-tr", "tr-x"])
def test_pack_for_takes_the_primary_subtag_in_any_case(language: str) -> None:
    assert pack_for(language) is TURKISH


@pytest.mark.parametrize("language", ["en", "EN", "En", "en-US", "en-GB", "EN-gb"])
def test_pack_for_serves_english_by_its_primary_subtag(language: str) -> None:
    assert pack_for(language) is ENGLISH


@pytest.mark.parametrize("language", ["de", "", "-tr", "-en", "turkish", "english", "t", "e"])
def test_pack_for_refuses_every_other_language(language: str) -> None:
    with pytest.raises(UnsupportedLanguage) as excinfo:
        pack_for(language)

    assert str(excinfo.value) == "language_unsupported"
    assert excinfo.value.args == ("language_unsupported",)


def test_the_unsupported_message_never_carries_the_value() -> None:
    with pytest.raises(UnsupportedLanguage) as excinfo:
        pack_for("xq-SECRETVALUE")

    assert "SECRETVALUE" not in str(excinfo.value)
    assert "xq" not in str(excinfo.value)


def test_turkish_and_english_are_supported() -> None:
    assert SUPPORTED == ("tr", "en")
    assert (TURKISH.code, ENGLISH.code) == ("tr", "en")


def test_the_engine_never_imports_a_pack() -> None:
    tree = ast.parse(Path(str(masker.__file__)).read_text(encoding="utf-8"))
    modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}

    assert "voxrelay.pii.lang" in modules
    assert not any(str(module).startswith("voxrelay.pii.lang.") for module in modules)


@pytest.mark.parametrize("module", [lang, tr_pack, en_pack, normalize])
def test_the_language_modules_are_pure(module: ModuleType) -> None:
    assert not (imported_roots(module) & PURE_FORBIDDEN)


# ---------------------------------------------------------------------------------------------
# the Turkish pack delegates to the Turkish modules


def test_turkish_is_a_language_pack() -> None:
    pack: LanguagePack = TURKISH

    assert pack.code == "tr"


def test_turkish_single_pass_finds_the_phone_and_spares_the_booking() -> None:
    spans = TURKISH.single_pass_spans(PHONE_TEXT, YEAR)

    assert [(span.type, PHONE_TEXT[span.start : span.end]) for span in spans] == [
        (PiiType.PHONE, "0532 123 45 67")
    ]
    assert masker.single_pass_spans(PHONE_TEXT, YEAR, pack=TURKISH) == spans


def test_turkish_protected_spans_are_the_booking_spans() -> None:
    assert TURKISH.protected_spans(PHONE_TEXT) == protected_in(PHONE_TEXT)
    assert TURKISH.protected_spans(PHONE_TEXT)


def test_turkish_names_delegate_to_the_names_module() -> None:
    text = "Adım Zeynep Kaya, ben Deniz"
    excluded = [Span(0, 4, PiiType.NUMBER, Detector.CONTEXT)]

    assert TURKISH.find_patterns(text) == find_patterns(text)
    assert TURKISH.usable_names(["Bay Deniz", "[NAME]"]) == usable_names(["Bay Deniz", "[NAME]"])
    assert TURKISH.name_spans(text, ["Zeynep"], Detector.LLM, exclude=excluded) == name_spans(
        text, ["Zeynep"], Detector.LLM, exclude=excluded
    )


def test_turkish_fold_is_the_ascii_fold() -> None:
    assert TURKISH.fold("İŞLİ Iğdır") == ascii_fold("İŞLİ Iğdır")


@pytest.mark.parametrize(
    ("text", "residue"),
    [
        ("mail adresim ahmet at gmail nokta com", True),
        ("212 345 678 12'den arayın", True),
        ("mail adresim [EMAIL]", False),
        ("randevu yarın saat 14:30", False),
    ],
)
def test_turkish_residue_is_either_check(text: str, residue: bool) -> None:
    assert TURKISH.has_residue(text) is residue


# ---------------------------------------------------------------------------------------------
# the shared normalizer


def _edit_word(word: str, digits: str) -> Callable[[str, Callable[[int], int]], list[Edit]]:
    def edits(base: str, raw_index: Callable[[int], int]) -> list[Edit]:
        at = base.find(word)
        if at < 0:
            return []
        end = at + len(word)
        return [Edit(at, end, digits, raw_index(at), raw_index(end - 1) + 1)]

    return edits


def test_normalize_without_word_edits_only_folds() -> None:
    text = "a\u200bb\tc \u0663"
    norm = normalize_with(text, None)

    assert norm.text == "ab c 3"
    assert norm.to_raw(0, 2) == (0, 3)
    assert normalize_numbers(text, words=False) == norm


def test_normalize_applies_a_pack_word_edit_and_maps_it_back() -> None:
    text = "x\u200b seven\u200bteen y"
    norm = normalize_with(text, _edit_word("seventeen", "17"))

    assert norm.text == "x 17 y"
    start, end = norm.to_raw(2, 4)
    assert text[start:end] == "seven\u200bteen"
    assert norm.to_raw(5, 6) == (len(text) - 1, len(text))


def test_normalize_with_a_pack_that_edits_nothing_keeps_the_text() -> None:
    norm = normalize_with("no number here", _edit_word("seventeen", "17"))

    assert norm.text == "no number here"
    assert norm.replacements == ()


def _string_constants(path: Path) -> set[str]:
    return {
        node.value
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def test_the_unsupported_language_code_and_message_are_defined_once() -> None:
    source = Path(lang.__file__).parents[1].parent  # src/voxrelay
    defining = sorted(
        path.relative_to(source).as_posix()
        for path in source.rglob("*.py")
        if _string_constants(path) & {"language_unsupported", "language not supported"}
    )

    assert defining == ["pii/lang/__init__.py"]
    assert (lang.LANGUAGE_UNSUPPORTED, lang.LANGUAGE_UNSUPPORTED_MESSAGE) == (
        "language_unsupported",
        "language not supported",
    )
    assert str(UnsupportedLanguage()) == lang.LANGUAGE_UNSUPPORTED
