"""English pack: generated fictional phones and cards are always masked, bookings never (pure).

Phones are random NANP and UK numbers, cards random Luhn-valid numbers; they are rendered written
(spaces, dashes, dots, parentheses, leaders) or spoken (digit words, `oh`, `double`, `triple`,
pauses and fillers between groups). Every value is made up on the spot.
"""

from hypothesis import given
from hypothesis import strategies as st

from voxrelay.pii.lang.en.context import context_spans
from voxrelay.pii.lang.en.detect import detect_all
from voxrelay.pii.model import PiiType, Span

_UNIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_FILLERS = ("uh", "um", "er", "okay", "so", "and", "yeah", "right", "sorry", "hmm")
_CARD_LEN = (13, 15, 16, 19)
_WRITTEN_SEPS = (" ", "-", ".", ", ", " - ")


def _digits(size: int) -> st.SearchStrategy[str]:
    return st.text(alphabet="0123456789", min_size=size, max_size=size)


@st.composite
def _nanp(draw: st.DrawFn) -> list[str]:
    area = draw(st.sampled_from("23456789")) + draw(_digits(2))
    exchange = draw(st.sampled_from("23456789")) + draw(_digits(2))
    return [area, exchange, draw(_digits(4))]


@st.composite
def _uk(draw: st.DrawFn) -> list[str]:
    kind = draw(st.integers(0, 2))
    if kind == 0:
        return ["07" + draw(_digits(3)), draw(_digits(6))]
    if kind == 1:
        return ["020", draw(_digits(4)), draw(_digits(4))]
    return ["01" + draw(_digits(3)), draw(_digits(6))]


def _luhn_check(body: str) -> str:
    total = 0
    for index, char in enumerate(reversed(body)):
        digit = int(char) * (2 if index % 2 == 0 else 1)
        total += digit - 9 if digit > 9 else digit  # noqa: PLR2004
    return str((10 - total % 10) % 10)


@st.composite
def _card(draw: st.DrawFn) -> list[str]:
    size = draw(st.sampled_from(_CARD_LEN))
    body = draw(st.sampled_from("3456")) + draw(_digits(size - 2))
    number = body + _luhn_check(body)
    return [number[index : index + 4] for index in range(0, size, 4)]


def _spoken_group(draw: st.DrawFn, group: str) -> str:
    words: list[str] = []
    index = 0
    while index < len(group):
        digit = group[index]
        run = len(group[index:]) - len(group[index:].lstrip(digit))
        if run >= 2 and draw(st.booleans()):  # noqa: PLR2004
            count = 3 if run >= 3 and draw(st.booleans()) else 2  # noqa: PLR2004
            word = (
                draw(st.sampled_from(["oh", "zero"])) if digit == "0" else _UNIT_WORDS[int(digit)]
            )
            words.append(f"{'triple' if count == 3 else 'double'} {word}")  # noqa: PLR2004
            index += count
            continue
        words.append(
            draw(st.sampled_from(["zero", "oh", "o"])) if digit == "0" else _UNIT_WORDS[int(digit)]
        )
        index += 1
    return " ".join(words)


def _spoken(draw: st.DrawFn, groups: list[str]) -> str:
    text = _spoken_group(draw, groups[0])
    for group in groups[1:]:
        pause = draw(st.sampled_from([", ", " ", ". ", ", {}, ", " {} "]))
        text += pause.format(draw(st.sampled_from(_FILLERS))) + _spoken_group(draw, group)
    return text


def _written(draw: st.DrawFn, groups: list[str], kind: str) -> str:
    sep = draw(st.sampled_from(_WRITTEN_SEPS))
    if kind == "nanp" and draw(st.booleans()):
        lead = draw(st.sampled_from(["", "+1 ", "1-"]))
        return f"{lead}({groups[0]}) {groups[1]}-{groups[2]}"
    if kind == "uk" and draw(st.booleans()):
        return "+44 " + sep.join([groups[0][1:], *groups[1:]])
    return sep.join(groups)


@st.composite
def _number(draw: st.DrawFn) -> tuple[str, PiiType]:
    kind = draw(st.sampled_from(["nanp", "uk", "card"]))
    groups = draw({"nanp": _nanp(), "uk": _uk(), "card": _card()}[kind])
    text = _spoken(draw, groups) if draw(st.booleans()) else _written(draw, groups, kind)
    return text, PiiType.CARD if kind == "card" else PiiType.PHONE


_BEFORE = ("my number is", "you can reach me at", "it's", "call me on", "the card is", "so", "")
_AFTER = ("", " thanks", ".", ", okay?", " and that's it", " at 4 pm", ", see you Tuesday")


def _spans(text: str) -> list[Span]:
    found = detect_all(text)
    return [*found.validated, *context_spans(text, found.validated, found.leftovers)]


@given(_number(), st.sampled_from(_BEFORE), st.sampled_from(_AFTER))
def test_generated_phones_and_cards_are_fully_covered(
    number: tuple[str, PiiType], before: str, after: str
) -> None:
    value, kind = number
    text = f"{before} {value}{after}"
    start = text.index(value)
    end = start + len(value)

    assert any(
        span.start <= start and end <= span.end and span.type is kind for span in _spans(text)
    ), kind


_HOURS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")
_MINUTES = ("", " fifteen", " thirty", " forty-five", " oh five", " twenty")
_AMPM = ("", " pm", " a.m.", " PM")
_DAYS = ("Monday", "Tuesday", "next Friday", "this Thursday", "tomorrow", "today")
_MONTHS = ("January", "March", "June", "September", "December")
_ORDINALS = ("first", "second", "fifth", "twelfth", "twenty-third", "thirty-first", "5th", "22nd")


@st.composite
def _booking_phrase(draw: st.DrawFn) -> str:
    hour = draw(st.sampled_from(_HOURS))
    minutes = draw(st.sampled_from(_MINUTES))
    kind = draw(st.integers(0, 5))
    if kind == 0:
        day = draw(st.sampled_from(_DAYS))
        return f"{day} at {hour}{minutes}{draw(st.sampled_from(_AMPM))}"
    if kind == 1:
        return f"at {hour}{minutes}{draw(st.sampled_from(_AMPM))}"
    if kind == 2:  # noqa: PLR2004
        return f"{draw(st.sampled_from(['half past', 'quarter to', 'a quarter past']))} {hour}"
    if kind == 3:  # noqa: PLR2004
        return f"{draw(st.sampled_from(_MONTHS))} {draw(st.sampled_from(_ORDINALS))}"
    if kind == 4:  # noqa: PLR2004
        return f"the {draw(st.sampled_from(_ORDINALS))} of {draw(st.sampled_from(_MONTHS))}"
    return f"{hour}{minutes} {draw(st.sampled_from(['pm', 'am']))}"


_LEADS = (
    "my phone number is 212 555 0147, so let's say",
    "my pin is 4 5 6 7 and let's say",
    "card number please, let's say",
    "my account number, so",
    "the cvv, uh, let's say",
)


@given(_booking_phrase(), st.sampled_from(_LEADS))
def test_generated_booking_phrases_are_never_masked(phrase: str, lead: str) -> None:
    text = f"{lead} {phrase} then"
    start = text.index(phrase, len(lead))
    end = start + len(phrase)

    assert not any(span.start < end and start < span.end for span in _spans(text)), phrase
