"""Leak review fixes in the English name rules (`voxrelay.pii.lang.en.names`).

Each case is a silent leak the review found: the name survived `mask_text(..., pack=ENGLISH)` and
`verify_masked` passed. They are checked through the engine and at module level. Every name is
fictional.
"""

from collections.abc import Iterable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.lang.en.names import find_patterns, name_spans, usable_names
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.masker import mask_text, verify_masked
from voxrelay.pii.model import Detector
from voxrelay.pii.text import en_casefold


def _masked(text: str, llm: Iterable[str] = ()) -> str:
    out = mask_text(text, llm, pack=ENGLISH, reference_year=2027).text
    verify_masked(out, 2027, pack=ENGLISH)
    return out


def _leaks(out: str, values: Iterable[str]) -> list[str]:
    folded = en_casefold(out)
    return [value for value in values if en_casefold(value) in folded]


def _spans(text: str, names: Iterable[str]) -> list[str]:
    found = name_spans(text, names, Detector.LLM, exclude=())
    return [text[span.start : span.end] for span in found]


# ---------------------------------------------------------------------------------------------
# Finding 2: name patterns


@pytest.mark.parametrize(
    ("text", "values", "strong"),
    [
        ("My name is, uh, Kevin Smith", ["kevin", "smith"], {"Kevin", "Smith"}),
        ("My name is... Kevin Smith", ["kevin", "smith"], {"Kevin", "Smith"}),
        ("My name is um Kevin", ["kevin"], {"Kevin"}),
        ("my name is: Kevin", ["kevin"], {"Kevin"}),
        ("my name's john smith", ["john", "smith"], {"john", "smith"}),
        ("Yeah my name is kevin smith and I'm calling", ["kevin", "smith"], {"kevin", "smith"}),
        ("name's priya patel, thanks", ["priya", "patel"], {"priya", "patel"}),
        ("my name is uh john", ["john"], {"john"}),
        ("My name is Kevin uh Smith", ["kevin", "smith"], {"Kevin", "Smith"}),
        ("My name is Kevin, um, Smith", ["kevin", "smith"], {"Kevin", "Smith"}),
        ("the name is Smith, John Smith", ["john", "smith"], {"John", "Smith"}),
        ("My name's Chris, Chris Evans.", ["chris", "evans"], {"Chris", "Evans"}),
        ("Last name O'Brien", ["o'brien", "brien"], {"O'Brien", "Brien"}),
        ("surname Patel, P A T E L", ["patel"], {"Patel"}),
        ("first name Kevin, last name Smith", ["kevin", "smith"], {"Kevin", "Smith"}),
        ("my name is April Ludgate", ["april", "ludgate"], {"April", "Ludgate"}),
    ],
)
def test_name_pattern_leaks(text: str, values: list[str], strong: set[str]) -> None:
    assert set(find_patterns(text).strong) >= strong
    assert _leaks(_masked(text), values) == []


@pytest.mark.parametrize(
    "text",
    [
        "my name is not on the account",
        "my name is spelled wrong on the bill",
        "my name is on the letter",
        "the name is Smith, and I can call",
        "My name is Kevin, Can I ask something?",
        "my name is will",
    ],
)
def test_lower_case_run_stops_at_function_words(text: str) -> None:
    strong = {en_casefold(name) for name in find_patterns(text).strong}

    assert strong.isdisjoint({"not", "on", "spelled", "wrong", "and", "can", "ask", "will"})


def test_lower_case_common_word_name_masks_only_its_own_occurrence() -> None:
    assert _masked("my name is will and I will call") == "my name is [NAME] and I will call"


def test_a_lone_month_after_my_name_is_is_no_strong_name() -> None:
    assert find_patterns("my name is Kevin May").strong == ("Kevin",)
    assert find_patterns("this is Tuesday Weld").strong == ("Weld",)
    assert (
        _masked("my name is Kevin Smith. Monday works") == "my name is [NAME] [NAME]. Monday works"
    )


def test_my_name_is_april_keeps_the_month_elsewhere() -> None:
    assert _masked("my name is April Ludgate, see you in April") == (
        "my name is [NAME] [NAME], see you in April"
    )


def test_a_repeated_name_needs_a_shared_word() -> None:
    assert find_patterns("the name is Smith, Kevin Jones").strong == ("Smith",)


# ---------------------------------------------------------------------------------------------
# Finding 3: LLM names against variant spellings


@pytest.mark.parametrize(
    ("text", "llm", "values"),
    [
        ("Smith's account, the Smiths, Mr Smith", ["Smith"], ["smith"]),
        ("The Joneses called", ["Jones"], ["jones"]),
        ("Jose Garcia called", ["José García"], ["jose", "garcia"]),
        ("José García called", ["Jose Garcia"], ["josé", "garcía"]),
        ("JOSÉ GARCÍA called", ["jose garcia"], ["josé", "garcía"]),
        ("Zoe called, Zoë called", ["Zoë"], ["zoe", "zoë"]),
        ("Zoe called, Zoë called", ["Zoe"], ["zoe", "zoë"]),
        ("DeAndre called, De'Andre called", ["De'Andre"], ["deandre", "andre"]),
        ("DeAndre called, De\u2019Andre called", ["DeAndre"], ["deandre", "andre"]),
        ("Siobhan O'Brien. OBrien. O\u2019Brien", ["O'Brien"], ["brien"]),
        ("O'Brien and OBrien", ["OBrien"], ["brien"]),
        ("Nguyen called", ["Nguyễn"], ["nguyen"]),
        ("Thanks, May.", ["May"], ["may"]),
        ("Hi May, how are you?", ["May"], ["may"]),
        ("Bye May", ["May"], ["may"]),
        ("Okay. May, can you hear me?", ["May"], ["may"]),
    ],
)
def test_llm_name_variants(text: str, llm: list[str], values: list[str]) -> None:
    assert _leaks(_masked(text, llm), values) == []


def test_variant_occurrences_at_module_level() -> None:
    assert _spans("the Smiths, Smith's, Smithson", ["Smith"]) == ["Smiths", "Smith"]
    assert _spans("Jose and JOSÉ", ["José"]) == ["Jose", "JOSÉ"]
    assert _spans("OBrien, O'Brien", ["O'Brien"]) == ["OBrien", "O'Brien"]
    assert _spans("De'Andre", ["DeAndre"]) == ["De'Andre"]
    assert _spans("Thanks, May. May 5th suits. Cheers May", ["May"]) == ["May", "May"]


def test_month_names_keep_their_booking_sense() -> None:
    assert _masked("May 5th suits, thanks May", ["May"]) == "May 5th suits, thanks [NAME]"
    assert _masked("May 5th suits, May", ["May"]) == "May 5th suits, May"
    assert _masked("Can we do May 5th? Thanks", ["May"]) == "Can we do May 5th? Thanks"
    assert _masked("Mondays suit me", ["Monday"]) == "Mondays suit me"


def test_plural_forms_of_common_word_names_stay_capitalised_only() -> None:
    assert _masked("he marks the Marks file", ["Mark"]) == "he marks the [NAME] file"


def test_short_names_get_no_plural() -> None:
    assert _spans("Jo and Jos", ["Jo"]) == ["Jo"]


@pytest.mark.parametrize(
    ("text", "llm"),
    [
        ("My name is José. I'm Jose.", []),
        ("My name is Jose. I'm JOSÉ, Jose here.", ["José"]),
        ("My name is OBrien. I'm O'Brien.", []),
        ("My name is O'Brien. I'm OBrien.", ["OBrien"]),
        ("My name is Smith. I'm Smiths. Hi Smiths", ["Smith"]),
        ("My name is DeAndre. I'm De'Andre.", []),
        ("This is Zoë speaking. Thanks Zoe", []),
    ],
)
def test_strong_and_weak_variants_never_overlap(text: str, llm: list[str]) -> None:
    out = _masked(text, llm)

    assert _leaks(out, ["jos", "brien", "smith", "andre", "zo"]) == []


NAME = st.sampled_from(["José", "Jose", "O'Brien", "OBrien", "Zoë", "Smith", "De'Andre"])
FRAME = st.sampled_from(
    ["My name is {}.", "I'm {}.", "Thanks {}.", "{} speaking.", "the {}s", "{}'s file", "{}"]
)


@given(st.lists(st.tuples(FRAME, NAME), min_size=1, max_size=5), st.lists(NAME, max_size=2))
def test_variant_mixes_never_raise_and_never_leak_named_ones(
    parts: list[tuple[str, str]], llm: list[str]
) -> None:
    text = " ".join(frame.format(name) for frame, name in parts)

    out = _masked(text, llm)

    named = {en_casefold(name) for name in llm}
    assert all(en_casefold(name) not in en_casefold(out) for name in named)


# ---------------------------------------------------------------------------------------------
# Finding 5: LLM output words that are not names


@pytest.mark.parametrize(
    ("candidates", "expected"),
    [
        (["Smith family"], ("Smith",)),
        (["the Smith household"], ("Smith",)),
        (["Kevin Smith Jr."], ("Kevin", "Smith")),
        (["Kevin Smith Sr", "Kevin Smith III"], ("Kevin", "Smith")),
        (["Kevin and Mary"], ("Kevin", "Mary")),
        (["Smith team"], ("Smith",)),
        (["Ahmed bin Rashid"], ("Ahmed", "bin Rashid", "Rashid")),
        (["Pieter van der Berg"], ("Pieter", "van der Berg", "Berg")),
        (["Van"], ("Van",)),
        (["Thanh Le"], ("Thanh", "Le")),
        (["Le Van Thanh"], ("Le Van Thanh", "Thanh")),
        (["Ahmed bin 42"], ("Ahmed",)),
        (["Maria de la Cruz"], ("Maria", "de la Cruz", "Cruz")),
        (["Pieter van der"], ("Pieter", "der")),
    ],
)
def test_usable_names_drop_words_that_are_no_names(
    candidates: list[str], expected: tuple[str, ...]
) -> None:
    assert usable_names(candidates) == expected


def test_particles_mask_only_inside_the_compound() -> None:
    text = "Ahmed bin Rashid called. The bin is full. Pieter van der Berg, the van is here."

    out = _masked(text, ["Ahmed bin Rashid", "Pieter van der Berg", "Smith family"])

    assert out == "[NAME] [NAME] called. The bin is full. [NAME] [NAME], the van is here."


def test_family_from_the_llm_is_not_masked_everywhere() -> None:
    assert _masked("The Smith family called about the family plan", ["Smith family"]) == (
        "The [NAME] family called about the family plan"
    )
