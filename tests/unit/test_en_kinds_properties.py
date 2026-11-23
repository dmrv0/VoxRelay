"""Properties of the English kinds: planted codes are fully covered, booking phrases untouched.

Generated fictional values only: NI numbers per HMRC's letter rules, postcodes of the six UK
shapes, made-up streets.
"""

from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.lang.en.kinds import kind_spans
from voxrelay.pii.lang.en.validators import nino_valid, postcode_valid
from voxrelay.pii.model import PiiType, Span

YEAR = 2027
_DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_FIRST = "ABCEGHJKLMNOPRSTWXYZ"
_SECOND = "ABCEGHJKLMNPRSTWXYZ"
_INWARD_LETTERS = "ABDEFGHJLNPQRSTUWXYZ"
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_NINO_KEYWORDS = ("my National Insurance number is", "NI number", "N I number:", "NINO")
_POSTCODE_KEYWORDS = ("my postcode is", "post code", "the postal code is")
_BOOKINGS = (
    "next Tuesday at four pm",
    "March 5th at 10:30",
    "the fifth of March",
    "tomorrow at half past two",
    "between 2 and 4 pm on Friday",
    "5 March 2027",
    "Monday, Tuesday or Wednesday",
    "at 3 o'clock",
    "on the 12th",
    "this Friday morning",
)
_SENTENCES = (
    "I live at 42 Larchmont Road, Oldham.",
    "Flat 3, 7 Rowan Close.",
    "my NI number is QQ 12 34 56 C.",
    "my postcode is SW1A 1AA.",
    "zip code 90210.",
    "my date of birth is 03/05/1985.",
    "the office is on Main Street.",
    "my birthday is March 5th.",
)


def _digit(draw: st.DrawFn, digit: str) -> str:
    if digit == "0":
        return draw(st.sampled_from(("zero", "oh")))
    return _DIGIT_WORDS[int(digit)]


def _spoken(draw: st.DrawFn, value: str) -> str:
    """`value` read out one letter or digit at a time."""
    return " ".join(_digit(draw, c) if c.isdigit() else c for c in value if not c.isspace())


@st.composite
def _nino(draw: st.DrawFn) -> str:
    prefix = draw(st.sampled_from(_FIRST)) + draw(st.sampled_from(_SECOND))
    digits = "".join(draw(st.lists(st.sampled_from("0123456789"), min_size=6, max_size=6)))
    value = prefix + digits + draw(st.sampled_from("ABCD"))
    if not nino_valid(value):
        value = "QQ" + value[2:]
    return value


@st.composite
def _postcode(draw: st.DrawFn) -> str:
    shape = draw(st.sampled_from(("A9", "A99", "A9A", "AA9", "AA99", "AA9A")))
    outward = "".join(
        draw(st.sampled_from(_UPPER)) if c == "A" else str(draw(st.integers(0, 9))) for c in shape
    )
    inward = str(draw(st.integers(0, 9))) + "".join(
        draw(st.lists(st.sampled_from(_INWARD_LETTERS), min_size=2, max_size=2))
    )
    value = f"{outward} {inward}"
    assert postcode_valid(value)
    return value


def _covered(spans: tuple[Span, ...], start: int, end: int, kind: PiiType) -> bool:
    """Every letter and digit of `[start, end)` is inside a span of `kind`."""
    return all(
        any(s.start <= i < s.end and s.type is kind for s in spans) for i in range(start, end)
    )


def _render(draw: st.DrawFn, value: str) -> str:
    form = draw(st.sampled_from(("written", "lower", "compact", "spoken")))
    if form == "spoken":
        return _spoken(draw, value)
    if form == "compact":
        return value.replace(" ", "")
    return value.lower() if form == "lower" else value


@st.composite
def _planted(draw: st.DrawFn) -> tuple[str, int, int, PiiType]:
    kind = draw(st.sampled_from((PiiType.NINO, PiiType.POSTCODE)))
    value = draw(_nino()) if kind is PiiType.NINO else draw(_postcode())
    keywords = _NINO_KEYWORDS if kind is PiiType.NINO else _POSTCODE_KEYWORDS
    head = f"{draw(st.sampled_from(('', 'Okay, ', 'Right. ')))}{draw(st.sampled_from(keywords))} "
    rendered = _render(draw, value)
    tail = draw(st.sampled_from(("", ".", ", thanks", " and that is it")))
    return head + rendered + tail, len(head), len(head) + len(rendered), kind


@given(_planted())
def test_a_valid_code_after_its_keyword_is_fully_covered(
    planted: tuple[str, int, int, PiiType],
) -> None:
    text, start, end, kind = planted

    assert _covered(kind_spans(text, (), YEAR), start, end, kind)


@given(_postcode(), st.sampled_from(("", "I live at 42 Larchmont Road, Oldham ")))
def test_a_written_upper_case_postcode_needs_no_keyword(value: str, head: str) -> None:
    text = f"{head}{value}"

    assert _covered(kind_spans(text, (), YEAR), len(head), len(text), PiiType.POSTCODE)


@given(_nino())
def test_a_written_valid_ni_number_needs_no_keyword(value: str) -> None:
    text = f"it is {value[:2]} {value[2:4]} {value[4:6]} {value[6:8]} {value[8]}"

    assert _covered(kind_spans(text, (), YEAR), 6, len(text), PiiType.NINO)


@given(
    st.sampled_from(_BOOKINGS),
    st.lists(st.sampled_from(_SENTENCES), min_size=1, max_size=3),
    st.booleans(),
)
def test_a_booking_phrase_never_overlaps_a_kind_span(
    booking: str, sentences: list[str], booking_first: bool
) -> None:
    phrase = f"Can we do {booking}?"
    body = " ".join(sentences)
    text = f"{phrase} {body}" if booking_first else f"{body} {phrase}"
    start = text.index(phrase)
    end = start + len(phrase)

    spans = kind_spans(text, (), YEAR)

    assert not any(s.start < end and start < s.end for s in spans)
    assert len(spans) >= len(sentences) - sentences.count("my birthday is March 5th.")
