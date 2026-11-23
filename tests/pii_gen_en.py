"""Synthetic English call text with planted fictional PII, for the English masking property tests.

Everything is invented: names from a fixed list of made-up names, NANP `555-01xx` and Ofcom drama
`07700 900xxx` phones, Luhn test cards (`4111...` family), `example.com`/`example.org` e-mails,
SSN-shaped numbers, HMRC-example-style `QQ` NI numbers, standard example postcodes and made-up
streets. Each value is rendered written or spoken, with fillers, inside a sentence that names it.
"""

import re
from dataclasses import dataclass
from typing import Final

from hypothesis import strategies as st

from voxrelay.pii.text import en_casefold

FIRST_NAMES: Final = (
    "Oliver",
    "Megan",
    "Priya",
    "Tobias",
    "Harriet",
    "Desmond",
    "Imogen",
    "Rupert",
    "Anika",
    "Callum",
    "Freya",
    "Ezra",
)
LAST_NAMES: Final = (
    "Brandt",
    "Nandakumar",
    "Hartley",
    "Okafor",
    "Lindqvist",
    "Pemberton",
    "Ashworth",
    "Delacroix",
    "Fairbairn",
    "Kowalczyk",
)
STREET_NAMES: Final = ("Larchmont", "Ashdown", "Fernleigh", "Wexcombe", "Halverston", "Quillfield")
STREET_WORDS: Final = ("Road", "Street", "Avenue", "Lane", "Close", "Crescent", "Drive")
POSTCODES: Final = ("SW1A 1AA", "M1 1AE", "B33 8TH", "CR2 6XH", "DN55 1PT", "EC1A 1BB", "W1A 0AX")
NANP_AREAS: Final = ("212", "415", "617", "312", "202", "305")
MONTHS: Final = (
    "January",
    "February",
    "March",
    "April",
    "June",
    "July",
    "September",
    "October",
    "November",
    "December",
)
# Booking phrases that must survive masking verbatim (dates and times are the point of a call).
BOOKING_PHRASES: Final = (
    "next Tuesday at four pm",
    "Tuesday at four",
    "Friday at half past two",
    "the day after tomorrow in the afternoon",
    "Thursday at 4:30",
    "on 03/05/2027 at 10",
    "March 5th at 3 pm",
    "between 2 and 4 on Thursday",
    "tomorrow morning",
    "Monday at noon",
    "the 12th of April at quarter to five",
    "Wednesday at 9 am",
)
BOOKING_SENTENCES: Final = ("Can we do {}?", "Would {} work?", "Okay, {} it is.", "I'm free {}.")
# Sentences with a keyword and no value: a booking next to them must still survive.
KEYWORD_SENTENCES: Final = (
    "Can I take a phone number?",
    "Which card would you like to use?",
    "What is your email address?",
    "Could you confirm your postcode?",
    "Let me pull up the account.",
    "What is your date of birth?",
)
FILLER_SENTENCES: Final = (
    "Thanks for calling.",
    "Okay, let me check that for you.",
    "Sure, no problem at all.",
    "The heating has been broken for a week.",
    "I was charged twice for my last order.",
    "Thank you for your patience.",
)
GAP_FILLERS: Final = (" ", ", ", ", uh, ", " um ", ", okay, ", " er ", ", yeah, ", ", got it, ")
WRITTEN_GAPS: Final = (" ", "-", ".")

_UNITS: Final = "zero one two three four five six seven eight nine".split()
_TEENS: Final = (
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
)
_TENS: Final = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINALS: Final = (
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth"
).split()
_SPOKEN_DIGIT: Final = {
    **{word: str(value) for value, word in enumerate(_UNITS)},
    "oh": "0",
    "o": "0",
}
_REPEAT: Final = {"double": 2, "triple": 3}
_WORD_RE: Final = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)?")
_TOKEN_RE: Final = re.compile(r"\d+|[^\W\d_]+")
_TAG_RE: Final = re.compile(r"\[[A-Z]+\]")


@dataclass(frozen=True)
class Planted:
    """One planted value: its sentence and every form that must not survive masking.

    `words` are casefolded words (or word runs) that must not be words of the masked text,
    `raw` casefolded substrings that must not occur in it, `digits` a digit string that must not
    occur in any digit stream of it (spoken digits included), `compact` an alphanumeric string
    that must not occur in its casefolded letters and digits.
    """

    kind: str
    text: str
    words: tuple[str, ...] = ()
    raw: tuple[str, ...] = ()
    digits: str | None = None
    compact: str | None = None


@dataclass(frozen=True)
class EnglishCall:
    """A generated call: its text, the names an LLM would report, planted values, bookings."""

    text: str
    names: tuple[str, ...]
    planted: tuple[Planted, ...]
    bookings: tuple[str, ...]


# ---------------------------------------------------------------------------------------------
# spoken numbers


def number_words(value: int) -> str:
    """Canonical English words for 0..99 (`forty two`, `seventeen`, `nine`)."""
    if value < 10:  # noqa: PLR2004
        return _UNITS[value]
    if value < 20:  # noqa: PLR2004
        return _TEENS[value - 10]
    tens, unit = divmod(value, 10)
    return _TENS[tens] if unit == 0 else f"{_TENS[tens]} {_UNITS[unit]}"


def year_words(year: int) -> str:
    """`nineteen eighty six`, `nineteen oh five`."""
    high, low = divmod(year, 100)
    tail = f"oh {_UNITS[low]}" if low < 10 else number_words(low)  # noqa: PLR2004
    return f"{number_words(high)} {tail}"


@st.composite
def spoken_group(draw: st.DrawFn, group: str) -> str:
    """One dictated digit group: a word per digit, `oh` or `zero` for 0, `double X` for a pair."""
    words: list[str] = []
    index = 0
    while index < len(group):
        digit = group[index]
        pair = index + 1 < len(group) and group[index + 1] == digit
        if pair and draw(st.booleans()):
            words += ["double", _zero(draw, digit)]
            index += 2
            continue
        words.append(_zero(draw, digit))
        index += 1
    return " ".join(words)


def _zero(draw: st.DrawFn, digit: str) -> str:
    return draw(st.sampled_from(("oh", "zero"))) if digit == "0" else _UNITS[int(digit)]


@st.composite
def rendered_groups(draw: st.DrawFn, groups: tuple[str, ...], written_gaps: tuple[str, ...]) -> str:
    """`groups` written (one separator throughout) or spoken (a filler or pause between)."""
    if draw(st.booleans()):
        return draw(st.sampled_from(written_gaps)).join(groups)
    spoken = [draw(spoken_group(group)) for group in groups]
    text = spoken[0]
    for part in spoken[1:]:
        text += draw(st.sampled_from(GAP_FILLERS)) + part
    return text


def luhn_completed(body: str) -> str:
    """`body` plus the Luhn check digit that makes it valid."""
    total = 0
    for index, char in enumerate(reversed(body)):
        value = int(char)
        if index % 2 == 0:
            value = value * 2 - 9 if value > 4 else value * 2  # noqa: PLR2004
        total += value
    return body + str((10 - total % 10) % 10)


def _digits(draw: st.DrawFn, size: int) -> str:
    return draw(st.text(alphabet="0123456789", min_size=size, max_size=size))


# ---------------------------------------------------------------------------------------------
# planted values


@st.composite
def phone(draw: st.DrawFn) -> Planted:
    groups: tuple[str, ...]
    if draw(st.booleans()):
        area, tail = draw(st.sampled_from(NANP_AREAS)), "01" + _digits(draw, 2)
        groups = (area, "555", tail)
    else:
        groups = ("07700", "900" + _digits(draw, 3))
    digits = "".join(groups)
    body = draw(rendered_groups(groups, WRITTEN_GAPS))
    if draw(st.booleans()) and body[0].isdigit():
        body = _international(body)
    lead = draw(st.sampled_from(("My number is {}.", "Call me back on {}.", "It's {}, my mobile.")))
    return Planted("phone", lead.format(body), raw=(en_casefold(body),), digits=digits[-9:])


def _international(body: str) -> str:
    """`+44 7700 900123` for a UK number, `+1 (212) 555 0147` for a NANP one."""
    if body.startswith("0"):
        return "+44 " + body[1:]
    area, rest = body[:3], body[4:]
    return f"+1 ({area}) {rest}"


@st.composite
def card(draw: st.DrawFn) -> Planted:
    digits = luhn_completed("411111111111" + _digits(draw, 3))
    groups = tuple(digits[i : i + 4] for i in range(0, 16, 4))
    body = draw(rendered_groups(groups, (" ", "-")))
    lead = draw(st.sampled_from(("The card number is {}.", "My card is {}, a Visa.")))
    return Planted("card", lead.format(body), raw=(en_casefold(body),), digits=digits)


@st.composite
def ssn(draw: st.DrawFn) -> Planted:
    area = str(draw(st.integers(min_value=100, max_value=665)))
    group = f"{draw(st.integers(min_value=1, max_value=99)):02d}"
    serial = f"{draw(st.integers(min_value=1, max_value=9999)):04d}"
    body = draw(rendered_groups((area, group, serial), ("-", " ")))
    text = f"My social security number is {body}."
    return Planted("ssn", text, raw=(en_casefold(body),), digits=area + group + serial)


@st.composite
def sort_code(draw: st.DrawFn) -> Planted:
    groups = (
        f"{draw(st.integers(min_value=10, max_value=99))}",
        _digits(draw, 2),
        _digits(draw, 2),
    )
    body = draw(rendered_groups(groups, ("-", " ")))
    text = draw(st.sampled_from(("My sort code is {}.", "Sort code {}, thanks.")))
    return Planted("sort_code", text.format(body), raw=(en_casefold(body),), digits="".join(groups))


@st.composite
def account(draw: st.DrawFn) -> Planted:
    digits = str(draw(st.integers(min_value=1, max_value=9))) + _digits(draw, 7)
    body = draw(rendered_groups((digits[:4], digits[4:]), (" ", "")))
    text = draw(st.sampled_from(("My account number is {}.", "The account is {}, I think.")))
    return Planted("account", text.format(body), raw=(en_casefold(body),), digits=digits)


@st.composite
def nino(draw: st.DrawFn) -> Planted:
    digits, suffix = _digits(draw, 6), draw(st.sampled_from("ABCD"))
    if draw(st.booleans()):
        body = f"QQ {digits[:2]} {digits[2:4]} {digits[4:]} {suffix}"
    else:
        body = f"Q Q {draw(spoken_group(digits))} {suffix}"
    text = draw(st.sampled_from(("My National Insurance number is {}.", "NI number {}, yes.")))
    return Planted("nino", text.format(body), raw=(en_casefold(body),), compact=f"qq{digits}")


@st.composite
def postcode(draw: st.DrawFn) -> Planted:
    code = draw(st.sampled_from(POSTCODES))
    if draw(st.booleans()):
        body = code
    else:
        body = ", ".join(" ".join(_spell(char) for char in part) for part in code.split())
    text = draw(st.sampled_from(("The postcode is {}.", "My postcode is {}, thanks.")))
    compact = en_casefold(code.replace(" ", ""))
    return Planted("postcode", text.format(body), raw=(en_casefold(body),), compact=compact)


def _spell(char: str) -> str:
    return _UNITS[int(char)] if char.isdigit() else char


@st.composite
def address(draw: st.DrawFn) -> Planted:
    number = draw(st.integers(min_value=2, max_value=99))
    house = number_words(number) if draw(st.booleans()) else str(number)
    street = draw(st.sampled_from(STREET_NAMES))
    body = f"{house} {street} {draw(st.sampled_from(STREET_WORDS))}"
    text = draw(st.sampled_from(("I live at {}.", "My address is {}.", "Send it to {}, please.")))
    if text.startswith(("I live", "My address")) and draw(st.booleans()):
        body = en_casefold(body)
    return Planted(
        "address", text.format(body), words=(en_casefold(street),), raw=(en_casefold(body),)
    )


@st.composite
def date_of_birth(draw: st.DrawFn) -> Planted:
    day = draw(st.integers(min_value=1, max_value=20))
    month = draw(st.integers(min_value=1, max_value=len(MONTHS)))
    year = draw(st.integers(min_value=1940, max_value=2005))
    name = MONTHS[month - 1]
    forms = (
        f"{day:02d}/{month:02d}/{year}",
        f"{day} {name} {year}",
        f"{name} {day}, {year}",
        f"the {_ORDINALS[day - 1]} of {name} {year_words(year)}",
    )
    body = draw(st.sampled_from(forms))
    text = draw(st.sampled_from(("My date of birth is {}.", "I was born on {}.")))
    return Planted("dob", text.format(body), raw=(en_casefold(body), year_words(year), str(year)))


@st.composite
def email(draw: st.DrawFn) -> Planted:
    first, last = en_casefold(draw(st.sampled_from(FIRST_NAMES))), draw(st.sampled_from(LAST_NAMES))
    last = en_casefold(last)
    joiner, spoken_joiner = draw(
        st.sampled_from(((".", "dot"), ("_", "underscore"), ("-", "dash")))
    )
    domain, tld = draw(st.sampled_from((("example", "com"), ("example", "org"))))
    number = draw(st.one_of(st.none(), st.integers(min_value=21, max_value=99)))
    tail = "" if number is None else str(number)
    if draw(st.booleans()):
        body = f"{first}{joiner}{last}{tail}@{domain}.{tld}"
    else:
        spoken_tail = "" if number is None else f" {number_words(number)}"
        body = f"{first} {spoken_joiner} {last}{spoken_tail} at {domain} dot {tld}"
    text = draw(st.sampled_from(("My email is {}.", "The email address is {}, all lowercase.")))
    return Planted("email", text.format(body), words=(last, domain), raw=(en_casefold(body),))


@st.composite
def name(draw: st.DrawFn) -> tuple[Planted, str]:
    first, last = draw(st.sampled_from(FIRST_NAMES)), draw(st.sampled_from(LAST_NAMES))
    form = draw(
        st.sampled_from(
            (
                "My name is {first} {last}.",
                "Hello, this is {first} {last} speaking.",
                "It's {first} {last}, and thank you, Mr {last}.",
                "Thanks, {first}. Could you hold on, Ms {last}?",
                "My name is {first} {last}, it's {first}'s account.",
            )
        )
    )
    text = form.format(first=first, last=last)
    words = (en_casefold(first), en_casefold(last))
    return Planted("name", text, words=words), f"{first} {last}"


# ---------------------------------------------------------------------------------------------
# a whole call


@st.composite
def booking(draw: st.DrawFn) -> tuple[str, str]:
    """`(sentence, phrase)`: a booking phrase inside a sentence."""
    phrase = draw(st.sampled_from(BOOKING_PHRASES))
    return draw(st.sampled_from(BOOKING_SENTENCES)).format(phrase), phrase


@st.composite
def value_then_booking(draw: st.DrawFn) -> tuple[Planted, str]:
    """A value and a booking in one sentence (`Call me back on ..., next Tuesday at four pm.`)."""
    item = draw(st.one_of(phone(), email(), address()))
    phrase = draw(st.sampled_from(BOOKING_PHRASES))
    joiner = draw(st.sampled_from((", ", " and ", ", and ", ". ")))
    text = f"{item.text[:-1]}{joiner}{phrase} is fine."
    return Planted(item.kind, text, item.words, item.raw, item.digits, item.compact), phrase


VALUE_STRATEGIES: Final = (
    phone,
    card,
    ssn,
    sort_code,
    account,
    nino,
    postcode,
    address,
    date_of_birth,
    email,
)


@st.composite
def english_call(draw: st.DrawFn) -> EnglishCall:
    """A call of value sentences, names, bookings, keyword and filler sentences, shuffled."""
    planted = draw(st.lists(st.one_of([value() for value in VALUE_STRATEGIES]), max_size=5))
    combined = draw(st.lists(value_then_booking(), max_size=1))
    names = draw(st.lists(name(), max_size=2))
    bookings = draw(st.lists(booking(), max_size=3))
    others = draw(st.lists(st.sampled_from((*KEYWORD_SENTENCES, *FILLER_SENTENCES)), max_size=3))
    values = [*planted, *(item for item, _ in combined), *(item for item, _ in names)]
    sentences = [*(item.text for item in values), *(sentence for sentence, _ in bookings), *others]
    order = draw(st.permutations(sentences)) if sentences else []
    return EnglishCall(
        " ".join(order) or "Thanks for calling.",
        tuple(full for _, full in names),
        tuple(values),
        tuple(phrase for _, phrase in [*bookings, *combined]),
    )


# ---------------------------------------------------------------------------------------------
# leak checks


def digit_streams(masked: str) -> list[str]:
    """The digits of each stretch between two placeholders, spoken digits included (`oh` is 0,
    `double five` is 55); a placeholder ends a stretch."""
    streams: list[str] = []
    for part in _TAG_RE.split(masked):
        digits: list[str] = []
        tokens = [en_casefold(token) for token in _TOKEN_RE.findall(part)]
        for index, token in enumerate(tokens):
            if token.isdigit():
                digits.append(token)
            elif token in _SPOKEN_DIGIT:
                before = tokens[index - 1] if index else ""
                digits.append(_SPOKEN_DIGIT[token] * _REPEAT.get(before, 1))
        streams.append("".join(digits))
    return streams


def leaks(item: Planted, masked: str) -> list[str]:
    """The kinds of form in which `item` survived in `masked` (empty if none did)."""
    folded = en_casefold(masked)
    words = " ".join(en_casefold(word) for word in _WORD_RE.findall(masked))
    found: list[str] = []
    if any(re.search(rf"(?<![^\W\d_]){re.escape(word)}(?![^\W\d_])", words) for word in item.words):
        found.append("word")
    if any(form in folded for form in item.raw):
        found.append("raw")
    if item.digits is not None and any(item.digits in stream for stream in digit_streams(masked)):
        found.append("digits")
    compact = "".join(char for char in folded if char.isalnum())
    if item.compact is not None and item.compact in compact:
        found.append("compact")
    return found
