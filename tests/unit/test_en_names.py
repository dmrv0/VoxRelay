"""English names: patterns, spelled names, LLM-name filtering and occurrences (pure).

Every name here is fictional.
"""

import pytest

from tests.support import imported_roots
from voxrelay.pii.lang.en import names
from voxrelay.pii.lang.en.names import (
    COMMON_WORD_NAMES,
    HONORIFICS,
    NOT_NAMES,
    find_patterns,
    name_spans,
    pattern_names,
    usable_names,
)
from voxrelay.pii.model import Detector, PiiType, Span, WeakHit

PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}
CURLY = "\u2019"


def _weak(text: str) -> list[tuple[str, str]]:
    """`(name, text[start:end])` of every weak hit."""
    return [(hit.name, text[hit.start : hit.end]) for hit in find_patterns(text).weak]


def _spans(text: str, found: tuple[Span, ...]) -> list[str]:
    return [text[span.start : span.end] for span in found]


def test_constants() -> None:
    for title in ("mr", "mrs", "ms", "miss", "mx", "dr", "sir", "madam", "mister", "doctor"):
        assert title in HONORIFICS
    assert "professor" in HONORIFICS
    for word in ("monday", "may", "june", "today", "tomorrow", "i", "ok", "mr", "sorry", "great"):
        assert word in NOT_NAMES
    for word in ("will", "may", "mark", "bill", "grace", "hope", "rose", "june", "ruby", "wren"):
        assert word in COMMON_WORD_NAMES
    assert all(word == word.lower() for word in (*HONORIFICS, *NOT_NAMES, *COMMON_WORD_NAMES))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("My name is Oliver Brandt.", ("Oliver", "Brandt")),
        ("my name's Oliver", ("Oliver",)),
        (f"My name{CURLY}s Oliver", ("Oliver",)),
        ("The name's Brandt", ("Brandt",)),
        ("My name is Mary Ann Okafor, thanks", ("Mary", "Ann", "Okafor")),
        ("Hello, this is Megan speaking", ("Megan",)),
        ("This is Priya Nandakumar.", ("Priya", "Nandakumar")),
        ("Hi, this is Megan from the bank", ("Megan",)),
        ("this is Megan with the bank", ("Megan",)),
        ("Good morning. This is Megan and I can help", ("Megan",)),
        ("Megan speaking, how can I help?", ("Megan",)),
        ("Hello, Megan speaking.", ("Megan",)),
        ("thanks Oliver Brandt speaking", ("Oliver", "Brandt")),
        ("Hello Megan speaking", ("Megan",)),
        ("I'd like to speak to Dr. Okafor", ("Okafor",)),
        ("Mrs Patel called", ("Patel",)),
        ("MRS. PATEL called", ("PATEL",)),
        ("Professor Lindqvist will see you", ("Lindqvist",)),
        ("Mister Brandt, hello", ("Brandt",)),
        ("you can call me Liz", ("Liz",)),
        ("my surname is Brandt", ("Brandt",)),
        ("my last name is Brandt", ("Brandt",)),
        ("First name is Oliver", ("Oliver",)),
        ("It's Oliver from the bank", ("Oliver",)),
        ("it's Oliver Brandt calling", ("Oliver", "Brandt")),
        ("it's Oliver here", ("Oliver",)),
        ("I was speaking with Megan earlier", ("Megan",)),
        ("can I talk to Oliver please", ("Oliver",)),
        ("my name is May Brandt", ("May", "Brandt")),  # `name_spans` masks May next to Brandt
        ("My name is Dr Okafor", ("Okafor",)),
        ("Mr Brandt's account", ("Brandt",)),
    ],
)
def test_pattern_names(text: str, expected: tuple[str, ...]) -> None:
    assert pattern_names(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "this is Tuesday",
        "This is Tuesday at four",
        "this is great",
        "This is Great.",
        "this is the account",
        "I'm Sorry about that",
        "I'm calling about my order",
        "My name is",
        "my name is spelled like this",
        "Thank you, sir",
        "Thank you, Sir.",
        "OK",
        "This is OK.",
        "Mr I",
        "call me Tomorrow",
        "People speaking to us",
        "Customers speaking.",
        "Mark the date",
        "I will call you",
        "Can we do May 5th?",
        "Sometime in May",
        "my name is [NAME] [NAME]",
        "Mr [NAME] speaking",
        "Hello, this is Customer Service.",
        "I'll call me Back",
    ],
)
def test_no_strong_pattern(text: str) -> None:
    assert pattern_names(text) == ()


def test_pattern_names_are_deduplicated_in_first_seen_order() -> None:
    text = "My name is Oliver Brandt. Mr BRANDT, Oliver speaking."

    assert pattern_names(text) == ("Oliver", "Brandt")


def test_hyphenated_and_apostrophe_names_give_the_whole_and_its_parts() -> None:
    assert pattern_names("My name is Anna Smith-Jones") == ("Anna", "Smith-Jones", "Smith", "Jones")
    assert pattern_names("Mr O'Brien") == ("O'Brien", "Brien")
    assert pattern_names(f"Mr O{CURLY}Brien's file") == (f"O{CURLY}Brien", "Brien")


def test_a_name_with_a_not_name_part_is_not_a_name() -> None:
    assert pattern_names("Mr Smith-And Jones") == ("Jones",)


def test_patterns_run_on_the_detection_copy() -> None:
    assert pattern_names("My name is Oli\u200bver") == ("Oliver",)
    assert find_patterns("I'm Oli\u200bver").weak == (WeakHit("Oliver", 4, 11),)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I'm Oliver, calling about my order", [("Oliver", "Oliver")]),
        (f"I{CURLY}m Oliver", [("Oliver", "Oliver")]),
        ("I am Oliver Brandt", [("Oliver", "Oliver"), ("Brandt", "Brandt")]),
        ("It's Oliver.", [("Oliver", "Oliver")]),
        ("I think this is Acme's mistake", [("Acme", "Acme")]),
        ("Thank you, Megan.", [("Megan", "Megan")]),
        ("hi Megan, how are you", [("Megan", "Megan")]),
        ("I'm Sean O'Brien", [("Sean", "Sean"), ("Brien", "Brien")]),
        ("I'm Sorry", []),
        ("I'm Calling about", []),
        ("I'm Fine", []),
        ("i'm oliver", []),
        ("I'm [NAME]", []),
        ("Thank you, I'll call", []),
    ],
)
def test_weak_hits(text: str, expected: list[tuple[str, str]]) -> None:
    assert find_patterns(text).strong == ()
    assert _weak(text) == expected


def test_weak_hits_keep_their_offsets() -> None:
    (hit,) = find_patterns("Well I'm Oliver").weak

    assert (hit.name, hit.start, hit.end) == ("Oliver", 9, 15)


# ---------------------------------------------------------------------------------------------
# Spelled names


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Yes, that's H A R T L E Y.", ["H A R T L E Y"]),
        ("that is H-A-R-T-L-E-Y", ["H-A-R-T-L-E-Y"]),
        ("It's spelled H. A. R. T.", ["H. A. R. T"]),
        ("you spell it h a r t", ["h a r t"]),
        ("it is B E double N E double T", ["B E double N E double T"]),
        (
            "my surname is spelled S as in Sam, M as in Mike, I as in India, T, H",
            ["S", "Sam", "M", "Mike", "I", "India", "T, H"],
        ),
        ("Kowalski with K as in Kilo", ["K", "Kilo"]),
        ("N as in November", ["N", "November"]),
        ("Lee, that's L, E E as in Echo", ["L, E", "E", "Echo"]),
    ],
)
def test_spelled_names_are_weak_hits(text: str, expected: list[str]) -> None:
    assert [found for _, found in _weak(text)] == expected
    assert all(name == found for name, found in _weak(text))


def test_spelled_letters_right_after_a_pattern_name() -> None:
    text = "My name is Oliver Brandt, Brandt, B R A N D T."

    assert _weak(text) == [("B R A N D T", "B R A N D T")]
    assert _weak("I'm Hartley, H A R T L E Y") == [
        ("Hartley", "Hartley"),
        ("H A R T L E Y", "H A R T L E Y"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "we sell A B C batteries",
        "I A M here",
        "that's A B",
        "that's ABC",
        "that's A1 B2 C3",
        "that's O'Brien",
        "it's a lot",
        "My name is Oliver. We went to the shops and then far away from home, A B C",
    ],
)
def test_no_spelled_name(text: str) -> None:
    assert [found for _, found in _weak(text) if " " in found or len(found) == 1] == []


def test_a_long_letter_run_and_a_long_word_cost_linear_time() -> None:
    letters = "that's " + "A " * 50_000
    word = "My name is " + "A" * 100_000 + " speaking"

    (hit,) = find_patterns(letters).weak
    assert hit.end - hit.start == 99_999  # noqa: PLR2004
    assert find_patterns(word).strong == ()  # longer than any name part


# ---------------------------------------------------------------------------------------------
# usable_names


def test_usable_names() -> None:
    candidates = [
        "Oliver Brandt",
        " ",
        "Mr",
        "Dr.",
        "[PHONE]",
        "O",
        "Oli2",
        "a@b",
        "x" * 70,
        "Madam",
        "oliver",
    ]

    assert usable_names(candidates) == ("Oliver", "Brandt")


def test_usable_names_keep_length_bounds() -> None:
    assert usable_names(["Al", "x" * 64]) == ("Al", "x" * 64)
    assert usable_names(["x" * 65]) == ()
    assert usable_names([]) == ()


@pytest.mark.parametrize("apostrophe", ["'", CURLY, "\u02bc", "\u00b4", "`"])
def test_usable_names_drop_the_possessive(apostrophe: str) -> None:
    assert usable_names([f"Oliver{apostrophe}s"]) == ("Oliver",)
    assert usable_names([f"OLIVER{apostrophe}S"]) == ("OLIVER",)


@pytest.mark.parametrize(
    "raw", ["Oliver,", '"Oliver"', "(Oliver)", "Oliver.", "-Oliver-", "Oliver'"]
)
def test_usable_names_strip_punctuation_at_both_ends(raw: str) -> None:
    assert usable_names([raw]) == ("Oliver",)


def test_usable_names_give_compounds_and_parts() -> None:
    assert usable_names(["Smith-Jones"]) == ("Smith-Jones", "Smith", "Jones")
    assert usable_names(["O'Brien's"]) == ("O'Brien", "Brien")


@pytest.mark.parametrize("junk", ["[PHONE]", "'s", "(), ", "[EMAIL]", "---", "[NAME]"])
def test_usable_names_reject_placeholders_and_empty_leftovers(junk: str) -> None:
    assert usable_names([junk]) == ()


# ---------------------------------------------------------------------------------------------
# name_spans


def test_name_spans_are_case_insensitive() -> None:
    text = "OLIVER and oliver, Oliver."

    found = name_spans(text, ["Oliver"], Detector.LLM, exclude=())

    assert _spans(text, found) == ["OLIVER", "oliver", "Oliver"]


def test_possessive_stays_outside_the_span() -> None:
    for apostrophe in ("'", CURLY, "\u02bc"):
        text = f"Oliver{apostrophe}s account"
        assert name_spans(text, ["Oliver"], Detector.PATTERN, exclude=()) == (
            Span(0, 6, PiiType.NAME, Detector.PATTERN),
        )


def test_apostrophe_names_match_any_apostrophe() -> None:
    text = f"O'Brien and O{CURLY}Brien"

    assert _spans(text, name_spans(text, ["O'Brien"], Detector.LLM, exclude=())) == [
        "O'Brien",
        f"O{CURLY}Brien",
    ]


def test_name_not_inside_words() -> None:
    assert name_spans("Olivera and 2Oliver", ["Oliver"], Detector.LLM, exclude=()) == ()


def test_name_spans_longest_name_first_and_no_overlap() -> None:
    text = "Anna Smith-Jones"

    spans = name_spans(text, ["Smith", "Smith-Jones", "Jones"], Detector.LLM, exclude=())

    assert _spans(text, spans) == ["Smith-Jones"]


def test_name_spans_skip_excluded_ranges() -> None:
    exclude = (Span(5, 9, PiiType.EMAIL, Detector.REGEX),)

    spans = name_spans("Liz; Liz Liz", ["Liz"], Detector.LLM, exclude=exclude)

    assert [(span.start, span.end) for span in spans] == [(0, 3), (9, 12)]


def test_common_word_names_match_only_capitalised() -> None:
    text = "Will called. I will check. WILL said, will he?"

    spans = name_spans(text, ["Will"], Detector.LLM, exclude=())

    assert [(span.start, span.end) for span in spans] == [(0, 4), (27, 31)]


def test_calendar_name_only_next_to_a_title_or_a_name_part() -> None:
    text = "May Brandt called in May. Mrs. May said May 5th, Brandt May, Mrs June."

    spans = name_spans(text, ["May", "Brandt", "June"], Detector.LLM, exclude=())

    assert _spans(text, spans) == ["May", "Brandt", "May", "Brandt", "May", "June"]
    assert [span.start for span in spans] == [0, 4, 31, 49, 56, 65]


def test_calendar_name_beside_an_excluded_name() -> None:
    exclude = (
        Span(0, 6, PiiType.NAME, Detector.PATTERN),
        Span(7, 10, PiiType.EMAIL, Detector.REGEX),
    )

    spans = name_spans("Brandt x@y Monday", ["Monday"], Detector.LLM, exclude=exclude)

    assert spans == ()
    assert name_spans("Brandt Monday", ["Monday"], Detector.LLM, exclude=exclude[:1]) == (
        Span(7, 13, PiiType.NAME, Detector.LLM),
    )


def test_name_spans_use_the_detection_copy() -> None:
    (span,) = name_spans("Oli\u200bver came", ["Oliver"], Detector.LLM, exclude=())
    assert (span.start, span.end) == (0, 7)
    (span,) = name_spans("Oliver came", ["Oli\u200bver", ""], Detector.LLM, exclude=())
    assert (span.start, span.end) == (0, 6)


def test_dotted_capital_i_name_is_found_in_plain_text() -> None:
    (span,) = name_spans("today ivo came", ["İvo"], Detector.LLM, exclude=())

    assert (span.start, span.end) == (6, 9)


def test_occurrences_of_one_name_never_overlap_each_other() -> None:
    assert name_spans("o'o'o", ["o'o"], Detector.LLM, exclude=()) == (
        Span(0, 3, PiiType.NAME, Detector.LLM),
    )


def test_many_occurrences_cost_linear_time() -> None:
    text = "Oliver May " * 20_000

    spans = name_spans(text, ["Oliver", "May"], Detector.LLM, exclude=())

    assert len(spans) == 40_000  # noqa: PLR2004


def test_names_module_is_pure() -> None:
    assert not (imported_roots(names) & PURE_FORBIDDEN)
