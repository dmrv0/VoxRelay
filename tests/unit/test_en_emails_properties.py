"""English pack: e-mail properties (`voxrelay.pii.lang.en.emails`, `...en.residual`; hypothesis).

Everything is generated: made-up letter strings for local parts and labels, small numbers read
out as words. An address rendered spoken or written is always covered whole by one span, and the
masked text has no e-mail residue; sentences of common English words that hold `at` and `dot`
but no address never produce a span.
"""

from dataclasses import dataclass
from typing import Final

from hypothesis import assume, given
from hypothesis import strategies as st

from voxrelay.pii.lang.en.emails import _JOINERS, _KEYWORD_RE, _STOP_WORDS, detect_emails
from voxrelay.pii.lang.en.numbers import is_number_word
from voxrelay.pii.lang.en.residual import has_email_residue
from voxrelay.pii.lang.en.temporal import is_booking_word, is_calendar_word, protected_in
from voxrelay.pii.model import overlaps

ASCII_LOWER: Final = "abcdefghijklmnopqrstuvwxyz"
_UNITS: Final = "one two three four five six seven eight nine".split()
_TEENS: Final = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen".split()
_TENS: Final = "twenty thirty forty fifty sixty seventy eighty ninety".split()
TLDS: Final = ("com", "net", "org", "edu", "gov", "io", "info", "biz", "uk", "us", "me", "dev")
PLAIN_TLDS: Final = ("com", "net", "org", "edu", "gov", "io", "info", "biz", "uk")
PROVIDERS: Final = ("gmail", "outlook", "hotmail", "yahoo", "icloud", "protonmail")
_RESERVED: Final = frozenset(
    {
        *_STOP_WORDS,
        *_JOINERS,
        *TLDS,
        *PROVIDERS,
        *"at sign symbol dot period point double triple all one word lowercase spaces".split(),
        *"week weeks month months day days next past half quarter morning evening".split(),
        *"afternoon night later couple few minute minutes hour hours".split(),
    }
)
PREFIXES: Final = (
    "",
    "my email is ",
    "it's ",
    "Sure, ",
    "email me at ",
    "Okay. ",
    "the address is ",
    "yes, my e-mail address is ",
)
SUFFIXES: Final = ("", ".", ", all one word", " thanks", "?", ", thank you", ". Bye")


def _plain(word: str) -> bool:
    return (
        word not in _RESERVED
        and not is_number_word(word)
        and not is_booking_word(word)
        and not is_calendar_word(word)
        and _KEYWORD_RE.search(word) is None
    )


WORDS: Final = st.text(alphabet=ASCII_LOWER, min_size=3, max_size=8).filter(_plain)


def _spoken_number(value: int) -> str:
    if value < 10:  # noqa: PLR2004
        return _UNITS[value - 1]
    if value < 19:  # noqa: PLR2004
        return _TEENS[value - 10]
    tens, unit = divmod(value, 10)
    return _TENS[tens - 2] + ("" if unit == 0 else f" {_UNITS[unit - 1]}")


@dataclass(frozen=True)
class Case:
    text: str
    start: int
    end: int


@st.composite
def spoken_piece(draw: st.DrawFn) -> str:
    kind = draw(st.sampled_from(("word", "word", "spelled", "number", "digits")))
    if kind == "word":
        return draw(WORDS)
    if kind == "spelled":
        return " ".join(draw(st.lists(st.sampled_from(ASCII_LOWER), min_size=3, max_size=5)))
    if kind == "number":
        return _spoken_number(draw(st.integers(min_value=1, max_value=98)))
    return str(draw(st.integers(min_value=1, max_value=9999)))


@st.composite
def spoken_domain(draw: st.DrawFn) -> str:
    labels = draw(st.lists(st.one_of(WORDS, st.sampled_from(PROVIDERS)), min_size=1, max_size=2))
    sep = draw(st.sampled_from((" dot ", " dot ", " period ", " point ", " . ")))
    if sep == " dot ":
        tld = draw(st.sampled_from((*TLDS, "co dot uk", "ac dot uk")))
    else:
        tld = draw(st.sampled_from(PLAIN_TLDS))
    return sep.join([*labels, tld])


@st.composite
def spoken_case(draw: st.DrawFn) -> Case:
    pieces = draw(st.lists(spoken_piece(), min_size=1, max_size=3))
    local = pieces[0]
    for piece in pieces[1:]:
        joiner = draw(
            st.sampled_from((" ", " dot ", " underscore ", " dash ", " hyphen ", " plus "))
        )
        local += joiner + piece
    marker = draw(st.sampled_from((" at ", " at ", " at sign ", " at symbol ", " @ ")))
    body = local + marker + draw(spoken_domain())
    return _case(draw, body)


@st.composite
def written_case(draw: st.DrawFn) -> Case:
    pieces = draw(st.lists(WORDS, min_size=1, max_size=3))
    local = pieces[0]
    for piece in pieces[1:]:
        local += draw(st.sampled_from((".", "_", "-", " "))) + piece
    if draw(st.booleans()):
        local += str(draw(st.integers(min_value=1, max_value=9999)))
    labels = draw(st.lists(st.one_of(WORDS, st.sampled_from(PROVIDERS)), min_size=1, max_size=3))
    tld = draw(
        st.one_of(st.sampled_from(TLDS), st.text(alphabet=ASCII_LOWER, min_size=2, max_size=6))
    )
    at = draw(st.sampled_from(("@", " @ ", "@ ", " @")))
    return _case(draw, f"{local}{at}{'.'.join([*labels, tld])}")


def _case(draw: st.DrawFn, body: str) -> Case:
    prefix = draw(st.sampled_from(PREFIXES))
    suffix = draw(st.sampled_from(SUFFIXES))
    text = f"{prefix}{body}{suffix}"
    start, end = len(prefix), len(prefix) + len(body)
    # A generated pair of words may form a booking phrase; a local part rightly stops there.
    assume(not overlaps(start, end, protected_in(text)))
    return Case(text, start, end)


def _masked(text: str) -> str:
    for span in sorted(detect_emails(text), reverse=True):
        text = f"{text[: span.start]}[EMAIL]{text[span.end :]}"
    return text


def _assert_covered(case: Case) -> None:
    spans = detect_emails(case.text)

    assert any(span.start <= case.start and case.end <= span.end for span in spans)
    assert not has_email_residue(_masked(case.text))


@given(spoken_case())
def test_a_spoken_address_is_covered_whole_and_leaves_no_residue(case: Case) -> None:
    _assert_covered(case)


@given(written_case())
def test_a_written_address_is_covered_whole_and_leaves_no_residue(case: Case) -> None:
    _assert_covered(case)


COMMON: Final = (
    *"i you we they it the a an this that my your our at at at dot point period on in".split(),
    *"to of".split(),
    *"for with see look meet stay arrive office home work bill least two weeks four five".split(),
    *"tuesday tomorrow pm noon later about order number account please thanks and then".split(),
    *"after lunch store station end time trial email address mail live polka dress".split(),
)
_GAPS: Final = (" ", " ", " ", ", ", ". ", "? ")


@given(
    st.lists(st.tuples(st.sampled_from(COMMON), st.sampled_from(_GAPS)), min_size=2, max_size=14)
)
def test_common_sentences_with_at_and_dot_are_never_an_address(
    words: list[tuple[str, str]],
) -> None:
    assume(sum(word == "dot" for word, _ in words) <= 1)
    text = "".join(word + gap for word, gap in words).strip()

    assert detect_emails(text) == ()
    assert not has_email_residue(text)
