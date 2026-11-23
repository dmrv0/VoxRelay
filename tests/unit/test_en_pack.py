"""The English pack: its composition of the English modules behind `LanguagePack` (pure).

Synthetic strings only (fictional names, NANP 555-01xx and Ofcom drama numbers, test cards).
"""

import ast
from pathlib import Path

import pytest

from voxrelay.pii import masker
from voxrelay.pii.lang import LanguagePack
from voxrelay.pii.lang.en.names import find_patterns, name_spans, usable_names
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.lang.en.temporal import protected_in
from voxrelay.pii.model import Detector, PiiType, Span
from voxrelay.pii.text import en_casefold

YEAR = 2027
LANG_DIR = Path(str(masker.__file__)).parent / "lang"


def _found(text: str) -> list[tuple[PiiType, str]]:
    return [
        (span.type, text[span.start : span.end]) for span in ENGLISH.single_pass_spans(text, YEAR)
    ]


def test_english_is_a_language_pack() -> None:
    pack: LanguagePack = ENGLISH

    assert pack.code == "en"


def test_single_pass_finds_the_phone_and_spares_the_booking() -> None:
    text = "my number is 212 555 0147, see you Tuesday at 4:30"

    assert _found(text) == [(PiiType.PHONE, "212 555 0147")]
    assert masker.single_pass_spans(text, YEAR, pack=ENGLISH) == ENGLISH.single_pass_spans(
        text, YEAR
    )


def test_single_pass_finds_a_spoken_card_and_a_spoken_email() -> None:
    text = (
        "card is four one one one one one one one one one one one one one one one, "
        "email is oliver dot brandt at example dot com"
    )

    found = _found(text)

    assert [kind for kind, _ in found] == [PiiType.CARD, PiiType.EMAIL]
    assert found[1][1] == "oliver dot brandt at example dot com"


def test_an_email_holding_a_number_becomes_one_email() -> None:
    text = "write to 2125550147@example.com please"

    assert _found(text) == [(PiiType.EMAIL, "2125550147@example.com")]


def test_context_numbers_and_kinds_join_the_pass() -> None:
    text = (
        "my account number is 31 92 64 07, I live at 42 Larchmont Road, "
        "postcode SW1A 1AA, date of birth 14/03/1986"
    )

    kinds = [kind for kind, _ in _found(text)]

    assert kinds == [PiiType.NUMBER, PiiType.ADDRESS, PiiType.POSTCODE, PiiType.DOB]


def test_context_never_duplicates_a_validated_number() -> None:
    text = "phone number 07700 900123 and account number 4111 1111 1111 1111"

    assert _found(text) == [(PiiType.PHONE, "07700 900123"), (PiiType.CARD, "4111 1111 1111 1111")]


def test_protected_spans_are_the_booking_spans() -> None:
    text = "call me back next Tuesday at four pm"

    assert ENGLISH.protected_spans(text) == protected_in(text)
    assert ENGLISH.protected_spans(text)


def test_names_delegate_to_the_names_module() -> None:
    text = "My name is Oliver Brandt, I'm Megan"
    excluded = [Span(0, 2, PiiType.NUMBER, Detector.CONTEXT)]

    assert ENGLISH.find_patterns(text) == find_patterns(text)
    assert ENGLISH.usable_names(["Mr Brandt", "[NAME]"]) == usable_names(["Mr Brandt", "[NAME]"])
    assert ENGLISH.name_spans(text, ["Oliver"], Detector.LLM, exclude=excluded) == name_spans(
        text, ["Oliver"], Detector.LLM, exclude=excluded
    )


def test_fold_is_the_english_casefold_with_a_dotted_i() -> None:
    assert ENGLISH.fold("IVY İris") == en_casefold("IVY İris") == "ivy iris"


@pytest.mark.parametrize(
    ("text", "residue"),
    [
        ("email me at oliver at example dot com", True),
        ("call 212 555 0147 7 pm", True),
        ("email me at [EMAIL]", False),
        ("see you Tuesday at 4:30", False),
    ],
)
def test_residue_is_either_check(text: str, residue: bool) -> None:
    assert ENGLISH.has_residue(text) is residue


def _imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {str(node.module) for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}


@pytest.mark.parametrize(("own", "other"), [("en", "tr"), ("tr", "en")])
def test_a_pack_never_imports_another_pack(own: str, other: str) -> None:
    for path in sorted((LANG_DIR / own).glob("*.py")):
        assert not any(
            module.startswith(f"voxrelay.pii.lang.{other}") for module in _imports(path)
        ), path.name
