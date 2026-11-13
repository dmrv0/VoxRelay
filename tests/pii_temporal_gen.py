"""Task 4.6: generators for booking phrases written from the temporal grammar (synthetic only).

A booking phrase is a date and/or a time as callers say it: written or spoken, with case suffixes,
lists and ranges. Keyword sentences hold the words every fuzzy rule is anchored on, and `et`/`at`
verb phrases the words an e-mail marker is confused with. None of them holds a name, a number
that a validator accepts, an address or an e-mail.
"""

from dataclasses import dataclass
from typing import Final

from hypothesis import strategies as st

from tests.pii_gen import (
    DIGITS,
    group_sizes,
    pair_words,
    phone_digits,
    split_digits,
    tckn_digits,
    tr_iban_digits,
)
from voxrelay.pii.model import PiiType

MONTHS: Final = "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()
WEEKDAYS: Final = "Pazartesi Salı Çarşamba Perşembe Cuma Cumartesi Pazar".split()
_UNITS: Final = "sıfır bir iki üç dört beş altı yedi sekiz dokuz".split()
_APOSTROPHE_SUFFIXES: Final = ("'te", "'de", "'ta", "'da", "'e", "'a", "'ye", "'ya")
_ATTACHED_SUFFIXES: Final = ("te", "de", "ta", "da", "ye", "ya")
_SPACED_SUFFIXES: Final = ("e", "a", "de", "da", "te", "ta", "ye", "ya")
_CASE_SUFFIXES: Final = ("", "", "'da", "'de", "da", "a", "'a", "'dan")
_YEARS: Final = (2027, 2028)

# One sentence per anchor of a fuzzy rule; none holds PII.
KEYWORD_FAMILIES: Final = (
    "Telefon numaranızı aldım.",
    "Numaranız sistemde var.",
    "Kartınızla ödeme yapabilirsiniz.",
    "Kart numarası gerekmiyor.",
    "IBAN bilgisi gerekmiyor.",
    "TC kimlik numarası gerekmiyor.",
    "Adresinizi teyit ettim.",
    "Mail adresinizi kontrol edeceğim.",
    "E-posta adresiniz kayıtlı mı?",
    "Kızımın doğum günü yaklaşıyor,",
    "Doğum günü partisi var,",
    "Sokakta yürürken aradım,",
    "Bu sokak çok kalabalık,",
    "Bu cadde çok kalabalık,",
    "Apartmandayım şu an,",
    "Mahallemizdeki şube için",
    "Plakanızı söyler misiniz?",
    "Ben aradım.",
    "Ben gelemem, haber vereyim.",
)
VERB_PHRASES: Final = (
    "Lütfen not et.",
    "Teyit et lütfen.",
    "Kontrol et lütfen.",
    "Mesaj at lütfen.",
    "İptal et.",
    "Teslim et lütfen.",
    "Mail adresimi biliyorsunuz, lütfen not et.",
    "Mail adresinizi teyit et lütfen.",
    "Mail adresim yok at bakalım.",
    "Bunu not et; bu nokta net.",
    "Kontrol et, bu nokta net değil.",
)


def spoken_hour(hour: int) -> str:
    """The canonical Turkish words of an hour from 0 to 23."""
    if hour < 10:  # noqa: PLR2004
        return _UNITS[hour]
    tens, unit = divmod(hour, 10)
    head = "on" if tens == 1 else "yirmi"
    return head if unit == 0 else f"{head} {_UNITS[unit]}"


@st.composite
def _hour_token(draw: st.DrawFn, *, suffixed: bool = False) -> str:
    """`14`, `on dört`, `14:30`, `14.30`, optionally with a time suffix."""
    hour = draw(st.integers(min_value=0, max_value=23))
    minute = draw(st.integers(min_value=0, max_value=59))
    kind = draw(st.sampled_from(("digits", "words", "colon", "dot")))
    if kind == "digits":
        token = str(hour)
    elif kind == "words":
        token = spoken_hour(hour)
    elif kind == "colon":
        token = f"{hour:02d}:{minute:02d}"
    else:
        token = f"{hour}.{minute:02d}"
    if suffixed and kind in {"digits", "colon", "dot"}:
        token += draw(st.sampled_from((*_APOSTROPHE_SUFFIXES, *_ATTACHED_SUFFIXES)))
    return token


@st.composite
def _clock_time(draw: st.DrawFn) -> str:
    hour, minute = draw(st.integers(0, 23)), draw(st.integers(0, 59))
    return draw(st.sampled_from((f"{hour:02d}:{minute:02d}", f"{hour}.{minute:02d}")))


@st.composite
def _saat_spaced(draw: st.DrawFn) -> str:
    return f"saat {draw(st.integers(0, 23))} {draw(st.sampled_from(_SPACED_SUFFIXES))}"


@st.composite
def _saat_list(draw: st.DrawFn) -> str:
    items = [draw(_hour_token()) for _ in range(draw(st.integers(2, 7)))]
    joiner = draw(st.sampled_from((" ve ", " ya da ", " veya ")))
    return f"saat {', '.join(items[:-1])}{joiner}{items[-1]}"


@st.composite
def _clock_list(draw: st.DrawFn) -> str:
    hours = [draw(st.integers(8, 18)) for _ in range(draw(st.integers(2, 6)))]
    times = [f"{hour}.{draw(st.sampled_from(('00', '30')))}" for hour in hours]
    return f"{', '.join(times[:-1])} ve {times[-1]}"


@st.composite
def _hour_range(draw: st.DrawFn) -> str:
    low = draw(st.integers(8, 17))
    return f"{low}-{low + 1} arası"


def clock_phrase() -> st.SearchStrategy[str]:
    """A time of day: `saat 14`, `14:30`, `saat on, on bir ya da on iki`, `10-11 arası`, ..."""
    return st.one_of(
        _clock_time(),
        _hour_token().map(lambda token: f"saat {token}"),
        _hour_token(suffixed=True).map(lambda token: f"saat {token}"),
        _saat_spaced(),
        _saat_list(),
        _clock_list(),
        _hour_range(),
    )


@st.composite
def spoken_suffixed_hour(draw: st.DrawFn) -> str:
    """`on dörtte`, `üçe`, `üç buçukta`: a spoken hour that carries its own suffix."""
    return draw(
        st.sampled_from(
            ("on dörtte", "yirmi üçte", "üçte", "beşe", "ikiye", "altıda", "üç buçukta", "on birde")
        )
    )


@st.composite
def _day_month(draw: st.DrawFn) -> str:
    day = draw(st.integers(1, 23))
    written = draw(st.sampled_from((str(day), spoken_hour(day))))
    return f"{written} {draw(st.sampled_from(MONTHS))}{draw(st.sampled_from(_CASE_SUFFIXES))}"


@st.composite
def _numeric_date(draw: st.DrawFn) -> str:
    separator = draw(st.sampled_from((".", "/", "-")))
    parts = (draw(st.integers(1, 28)), draw(st.integers(1, 12)), draw(st.sampled_from(_YEARS)))
    return separator.join(map(str, parts))


@st.composite
def _day_list(draw: st.DrawFn) -> str:
    days = sorted(draw(st.sets(st.integers(1, 28), min_size=2, max_size=5)))
    return f"{', '.join(map(str, days))} {draw(st.sampled_from(MONTHS))}"


def date_phrase() -> st.SearchStrategy[str]:
    """A date: `5 Kasım`, `15 Mart 2027`, `05.03.2027`, `10, 11, 12 Kasım`, `Salı`, `yarın`..."""
    return st.one_of(
        _day_month(),
        st.builds(
            "{} {} {}".format,
            st.integers(1, 28),
            st.sampled_from(MONTHS),
            st.sampled_from(_YEARS),
        ),
        _numeric_date(),
        st.builds("{} {} 2027".format, st.integers(1, 28), st.integers(1, 12)),
        _day_list(),
        st.builds(
            "{}{}".format,
            st.sampled_from(MONTHS).map(str.lower),
            st.sampled_from(_CASE_SUFFIXES),
        ),
        st.builds("{}{}".format, st.sampled_from(WEEKDAYS), st.sampled_from(("", "'de", " günü"))),
        st.sampled_from(("yarın", "bugün", "öbür gün", "haftaya", "bu hafta", "gelecek hafta")),
    )


@st.composite
def booking_phrase(draw: st.DrawFn) -> str:
    """A date, a time, or both (any order of the usual forms), joined by space or comma."""
    parts: list[str] = []
    if draw(st.booleans()):
        parts.append(draw(date_phrase()))
    if not parts or draw(st.booleans()):
        parts.append(draw(st.one_of(clock_phrase(), spoken_suffixed_hour())))
    if len(parts) == 2 and draw(st.booleans()):  # noqa: PLR2004
        parts.reverse()
    return draw(st.sampled_from((" ", ", "))).join(parts)


@st.composite
def hour_list(draw: st.DrawFn) -> str:
    """Six to nine hours after `saat` (commas, `ve`, spaces, `saatler`) or as clock times."""
    hours = [draw(st.integers(8, 18)) for _ in range(draw(st.integers(6, 9)))]
    words = [spoken_hour(hour) for hour in hours]
    choices = (
        f"saat {', '.join(map(str, hours[:-1]))} ve {hours[-1]}",
        f"saat {' '.join(map(str, hours))}",
        f"saat {' '.join(words)}",
        f"saat {', '.join(words[:-1])} ya da {words[-1]}",
        f"saatler {', '.join(map(str, hours))}",
        f"saat olarak {' '.join(map(str, hours))}",
        f"{', '.join(map(str, hours))} saatleri",
        f"{' '.join(map(str, hours))} saatlerinden",
    )
    if draw(st.booleans()):
        return draw(st.sampled_from(choices))
    times = [f"{hour}.{draw(st.sampled_from(('00', '30')))}" for hour in hours]
    return f"{', '.join(times[:-1])} ve {times[-1]}"


# ---------------------------------------------------------------------------------------------
# Task 4.7: a valid number whose last group carries a time suffix (`0532 212 34 12'den`)

_DIGIT_SUFFIXES: Final = ("'den", "'dan", "'e", "'ye", "'a", "'ya", "'te", "'de", "'ta", "'da")
_WORD_SUFFIXES: Final = ("den", "dan", "ten", "tan", "e", "a", "ye", "ya", "te", "de", "ta", "da")
_NUMBER_LEADS: Final = ("Beni ", "Numaram ", "Bu numaraya mesaj atın, ", "Kayıtlı ", "")


@dataclass(frozen=True)
class SuffixedNumber:
    """A valid number in groups, its suffix, and the placeholder that must replace it."""

    lead: str
    body: str  # the groups, no suffix
    suffix: str  # what stays visible after the placeholder (`'den`, `ten`)
    types: frozenset[PiiType]


def luhn_digits(prefix: str) -> str:
    """`prefix` plus the check digit that makes it pass Luhn."""
    for check in DIGITS:
        total = 0
        for index, char in enumerate(reversed(prefix + check)):
            digit = int(char)
            if index % 2 == 1:
                digit = digit * 2 - (9 if digit > 4 else 0)  # noqa: PLR2004
            total += digit
        if total % 10 == 0:
            return prefix + check
    raise AssertionError("unreachable")  # pragma: no cover


@st.composite
def _valid_number(draw: st.DrawFn) -> tuple[str, str, frozenset[PiiType]]:
    """`(head, digits, types)`: a valid phone, TCKN, card or IBAN (`head` is `TR` or empty)."""
    kind = draw(st.sampled_from(("phone", "tckn", "card", "iban")))
    if kind == "phone":
        return "", draw(phone_digits()), frozenset({PiiType.PHONE, PiiType.CARD})
    if kind == "tckn":
        return "", draw(tckn_digits()), frozenset({PiiType.TCKN, PiiType.CARD})
    if kind == "card":
        body = draw(
            st.text(alphabet=DIGITS, min_size=15, max_size=15).filter(lambda d: d[0] != "0")
        )
        return "", luhn_digits(body), frozenset({PiiType.CARD})
    return "TR", draw(tr_iban_digits()), frozenset({PiiType.IBAN})


@st.composite
def suffixed_number(draw: st.DrawFn) -> SuffixedNumber:
    head, digits, types = draw(_valid_number())
    sizes = draw(group_sizes(len(digits), 2, 4))
    groups = split_digits(digits, sizes)
    as_words = draw(st.booleans()) and len(groups[-1]) == 2  # noqa: PLR2004
    separator = draw(st.sampled_from((" ", ", ") if as_words else (" ", ", ", "-", ".")))
    rendered = [
        pair_words(group) if as_words and len(group) == 2 else group  # noqa: PLR2004
        for group in groups
    ]
    body = head + (" " if head and as_words else "") + separator.join(rendered)
    suffix = draw(st.sampled_from(_WORD_SUFFIXES if as_words else _DIGIT_SUFFIXES))
    return SuffixedNumber(draw(st.sampled_from(_NUMBER_LEADS)), body, suffix, types)
