"""Task 4.4: synthetic generators and helpers shared by the masking property tests.

Everything is invented: random letter strings, standard-shaped numbers computed here, made-up
fillers. No real transcript text, no real names, numbers or addresses.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Final

from hypothesis import strategies as st

from voxrelay.pii.lang.tr.emails import _NOT_WORDS as SENTENCE_WORDS

TR_LOWER: Final = "abcçdefgğhıijklmnoöprsştuüvyz"
TR_FIRST: Final = "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZ"
ASCII_LOWER: Final = "abcdefghijklmnopqrstuvwxyz"
DIGITS: Final = "0123456789"
ASCII_FOLD: Final = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
WORD_RE: Final = re.compile(r"[^\W\d_]+")

NUMBER_WORDS_TR: Final = (
    "sıfır bir iki üç dört beş altı yedi sekiz dokuz on yirmi otuz kırk elli altmış yetmiş "
    "seksen doksan yüz bin"
).split()
_NUMBER_WORDS_FOLDED: Final = frozenset(
    {*NUMBER_WORDS_TR, *(word.translate(ASCII_FOLD) for word in NUMBER_WORDS_TR)}
)
_EXACT_RESERVED: Final = frozenset(
    {
        *"ocak şubat mart nisan mayıs haziran temmuz ağustos eylül ekim kasım aralık".split(),
        *"pazartesi salı çarşamba perşembe cuma cumartesi pazar bugün yarın".split(),
        *"bey hanım beyefendi hanımefendi bay bayan sayın ben adım ismim".split(),
        *"nokta tire alt çizgi bitişik kuyruklu işareti gün günü ayı".split(),
        *"tc no kat cep gsm et at saat".split(),
        *SENTENCE_WORDS,
    }
)
# The keyword rules match a prefix, so a generated word must not start with one of these.
_RESERVED_PREFIXES: Final = (
    "mail",
    "posta",
    "meyil",
    "adres",
    "telefon",
    "numara",
    "kimli",
    "kart",
    "iban",
    "hesa",
    "gsm",
    "plaka",
    "mahalle",
    "soka",
    "cadde",
    "bulvar",
    "apart",
    "daire",
    "doğ",
    "kuyruk",
    "işaret",
    "randevu",
    "rezervasyon",
)
TITLES: Final = ("Bey", "Hanım")


def tr_upper(text: str) -> str:
    """Upper case with the Turkish dotted/dotless i."""
    return "".join({"i": "İ", "ı": "I"}.get(char, char.upper()) for char in text)


def tr_lower(text: str) -> str:
    return "".join({"İ": "i", "I": "ı"}.get(char, char.lower()) for char in text)


def ascii_fold(text: str) -> str:
    return text.translate(ASCII_FOLD)


def capitalized(word: str) -> str:
    return tr_upper(word[0]) + word[1:]


def _decomposes(word: str) -> bool:
    """True if `word` is a concatenation of number words (joined dictation)."""
    folded = ascii_fold(word)
    reachable = [True] + [False] * len(folded)
    for end in range(1, len(folded) + 1):
        for start in range(end):
            if reachable[start] and folded[start:end] in _NUMBER_WORDS_FOLDED:
                reachable[end] = True
                break
    return reachable[-1]


def is_plain(word: str) -> bool:
    """A word no rule is allowed to treat specially (keywords, markers, number words, titles)."""
    return (
        word not in _EXACT_RESERVED
        and not word.startswith(_RESERVED_PREFIXES)
        and not _decomposes(word)
    )


def plain_words(min_size: int = 3, max_size: int = 8) -> st.SearchStrategy[str]:
    return st.text(alphabet=TR_LOWER, min_size=min_size, max_size=max_size).filter(is_plain)


def name_words(min_size: int = 4, max_size: int = 9) -> st.SearchStrategy[str]:
    """Capitalized made-up names (never `Name`, which would collide with the `[NAME]` tag)."""
    return st.builds(
        lambda head, tail: head + tail,
        st.sampled_from(TR_FIRST),
        st.text(alphabet=TR_LOWER, min_size=min_size - 1, max_size=max_size - 1),
    ).filter(lambda word: is_plain(tr_lower(word)) and tr_lower(word) != "name")


def trigrams(token: str) -> frozenset[str]:
    return frozenset(token[i : i + 3] for i in range(len(token) - 2))


def trigrams_of_text(text: str) -> frozenset[str]:
    grams: set[str] = set()
    for token in text.split():
        grams |= trigrams(token)
    return frozenset(grams)


def words_in(text: str) -> list[str]:
    """Lower-cased letter words of `text` (Turkish casefold)."""
    return [tr_lower(word) for word in WORD_RE.findall(text)]


def digit_streams(text: str) -> list[str]:
    """Maximal runs of Unicode decimal digits in `text`, each rewritten with ASCII digits."""
    streams: list[str] = []
    current: list[str] = []
    for char in text:
        value = unicodedata.decimal(char, -1)
        if value >= 0:
            current.append(str(value))
        elif current:
            streams.append("".join(current))
            current = []
    if current:
        streams.append("".join(current))
    return streams


# ---------------------------------------------------------------------------------------------
# valid synthetic numbers


def phone_digits() -> st.SearchStrategy[str]:
    return st.text(alphabet=DIGITS, min_size=9, max_size=9).map(lambda tail: "05" + tail)


@st.composite
def tckn_digits(draw: st.DrawFn) -> str:
    first = draw(st.integers(min_value=1, max_value=9))
    rest = draw(st.lists(st.integers(min_value=0, max_value=9), min_size=8, max_size=8))
    nine = [first, *rest]
    tenth = (sum(nine[0:9:2]) * 7 - sum(nine[1:8:2])) % 10
    ten = [*nine, tenth]
    return "".join(str(digit) for digit in [*ten, sum(ten) % 10])


def tr_iban_digits() -> st.SearchStrategy[str]:
    """The 24 digits after `TR` of a valid Turkish IBAN (check digits computed with mod 97)."""

    def build(bban: str) -> str:
        check = 98 - int(bban + "292700") % 97
        return f"{check:02d}{bban}"

    return st.text(alphabet=DIGITS, min_size=22, max_size=22).map(build)


# ---------------------------------------------------------------------------------------------
# splitting a number into dictated groups

_UNITS: Final = {
    str(i): w for i, w in enumerate("sıfır bir iki üç dört beş altı yedi sekiz dokuz".split())
}
_TENS: Final = {
    str(i + 1): w
    for i, w in enumerate("on yirmi otuz kırk elli altmış yetmiş seksen doksan".split())
}


def pair_words(pair: str) -> str:
    """Canonical Turkish words of a two-digit group (`05` is `sıfır beş`, `30` is `otuz`)."""
    tens, unit = pair[0], pair[1]
    if tens == "0":
        return f"{_UNITS['0']} {_UNITS[unit]}"
    return _TENS[tens] if unit == "0" else f"{_TENS[tens]} {_UNITS[unit]}"


def fit_sizes(sizes: list[int], total: int, low: int) -> list[int]:
    """Trim drawn group sizes to sum to `total`; no group is smaller than `low`."""
    fitted: list[int] = []
    remaining = total
    for size in sizes:
        if remaining <= 0:
            break
        fitted.append(min(size, remaining))
        remaining -= fitted[-1]
    if remaining > 0:
        fitted.append(remaining)
    if len(fitted) > 1 and fitted[-1] < low:
        # Task 4.4 builder fix: `fitted[-2] += fitted.pop()` pops first and then adds to the
        # wrong element, so the last group's digits were lost and generated numbers were invalid.
        tail = fitted.pop()
        fitted[-1] += tail
    return fitted


@st.composite
def group_sizes(draw: st.DrawFn, total: int, low: int, high: int) -> list[int]:
    count = -(-total // low) + 2
    drawn = draw(st.lists(st.integers(min_value=low, max_value=high), min_size=count))
    return fit_sizes(drawn, total, low)


def split_digits(digits: str, sizes: list[int]) -> list[str]:
    groups: list[str] = []
    position = 0
    for size in sizes:
        groups.append(digits[position : position + size])
        position += size
    return groups


def render_group(group: str, as_words: bool) -> str:
    return pair_words(group) if as_words and len(group) == 2 else group  # noqa: PLR2004


# ---------------------------------------------------------------------------------------------
# e-mail cases

MARKERS: Final = ("@", " @ ", " at ", " et ", " at işareti ", " et işareti ", " kuyruklu a ", "")
MAIL_KEYWORDS: Final = ("mail", "e-posta", "eposta", "meyil", "adres")
DOMAIN_SEPS: Final = (".", " . ", " nokta ", ". ", " .")
TLD_TAILS: Final = ("", ".tr", " nokta tr")
EMAIL_PREFIXES: Final = (
    "",
    "Evet. ",
    "Tamam, şimdi. ",
    "Peki. ",
    "e-posta adresim ",
    "mail adresi ",
)
SUFFIXES: Final = (" tamam, görüşürüz.", " şimdi devam edelim.", " teşekkürler.")
_SPOKEN_LOCAL: Final = ("seksen beş", "kırk iki", "yirmi üç", "otuz", "elli yedi", "doksan dokuz")
_JOINERS: Final = ("", "", "nokta", "tire", "alt çizgi")
_MAX_LOCAL_TOKENS: Final = 4


@dataclass(frozen=True)
class EmailCase:
    text: str
    secret_grams: frozenset[str]

    def leaked(self, masked: str) -> list[str]:
        return sorted(gram for gram in self.secret_grams if gram in masked)


@st.composite
def spoken_local(draw: st.DrawFn) -> tuple[str, set[str]]:
    """A spoken local part of at most four whitespace tokens, and the grams that identify it."""
    parts: list[str] = []
    grams: set[str] = set()
    used = 0
    for index in range(draw(st.integers(min_value=1, max_value=3))):
        kind = draw(st.sampled_from(("word", "word", "digits", "spoken")))
        if kind == "word":
            item, cost = draw(plain_words(3, 8)), 1
        elif kind == "digits":
            item, cost = draw(st.integers(min_value=100, max_value=9999).map(str)), 1
        else:
            item = draw(st.sampled_from(_SPOKEN_LOCAL))
            cost = len(item.split())
        joiner = draw(st.sampled_from(_JOINERS)) if index else ""
        total = used + cost + len(joiner.split())
        if total > _MAX_LOCAL_TOKENS:
            joiner = ""
            total = used + cost
        if total > _MAX_LOCAL_TOKENS:
            break
        parts.extend([joiner, item] if joiner else [item])
        grams |= trigrams_of_text(item)
        used = total
    return " ".join(parts), grams


TLD_LIKE: Final = ("com", "net", "org", "edu", "gov", "info", "io", "ai", "co", "tr")


@st.composite
def domain_parts(draw: st.DrawFn, *, marked: bool = True) -> tuple[str, set[str]]:
    """`label SEP label SEP tld [tail]` with random separators, and the label grams.

    Task 4.5 (M10): a domain with `nokta` (or, without a marker, a spaced dot) is only believable
    with a TLD-like last word or two labels, so the generator draws one of those for it.
    """
    labels: list[str] = []
    grams: set[str] = set()
    for _ in range(draw(st.integers(min_value=1, max_value=2))):
        label = draw(plain_words(3, 10))
        if draw(st.booleans()):
            label = f"{label}-{draw(plain_words(3, 5))}"
        labels.append(label)
        for piece in label.split("-"):
            grams |= trigrams(piece)
    tld = draw(st.text(alphabet=ASCII_LOWER, min_size=2, max_size=6))
    tail = draw(st.sampled_from(TLD_TAILS))
    seps = [draw(st.sampled_from(DOMAIN_SEPS)) for _ in labels]
    spoken = any("nokta" in sep for sep in seps) or "nokta" in tail
    spaced = any(sep != "." and "nokta" not in sep for sep in seps)
    if (spoken or (spaced and not marked)) and not tail and len(labels) < 2:  # noqa: PLR2004
        tld = draw(st.sampled_from(TLD_LIKE))
    return "".join(label + sep for label, sep in zip(labels, seps, strict=True)) + tld + tail, grams


@st.composite
def spoken_email_case(draw: st.DrawFn) -> EmailCase:
    local, local_grams = draw(spoken_local())
    marker = draw(st.sampled_from(MARKERS))
    domain, label_grams = draw(domain_parts(marked=marker not in {"", "@"}))
    keyword = draw(st.sampled_from(MAIL_KEYWORDS))
    prefix = draw(st.sampled_from(EMAIL_PREFIXES))
    suffix = draw(st.sampled_from(SUFFIXES))
    if marker == "":
        body = f"{keyword} {local} {domain}"
    elif marker == "@":
        body = f"{local}@{domain}"
    else:
        body = f"{local}{marker}{domain}"
    text = f"{prefix}{body}{suffix}"
    others = trigrams_of_text(f"{prefix} {suffix} {marker} {keyword} nokta tire alt çizgi tr")
    return EmailCase(text, frozenset((local_grams | label_grams) - others))


@st.composite
def written_email_case(draw: st.DrawFn) -> EmailCase:
    """`ayşe.yılmaz@gmail.com` forms (Turkish letters, digits, optional spaces around `@`)."""
    pieces = draw(st.lists(plain_words(3, 8), min_size=1, max_size=3))
    joiners = draw(st.lists(st.sampled_from((".", "_", "-")), min_size=3, max_size=3))
    local = pieces[0]
    for joiner, piece in zip(joiners, pieces[1:], strict=False):
        local += joiner + piece
    if draw(st.booleans()):
        local += str(draw(st.integers(min_value=10, max_value=9999)))
    domain, label_grams = draw(domain_parts())
    at = draw(st.sampled_from(("@", " @ ", "@ ", " @")))
    prefix = draw(st.sampled_from(("", "Evet. ", "e-posta adresim ")))
    suffix = draw(st.sampled_from(SUFFIXES))
    grams: set[str] = set(label_grams)
    for piece in pieces:
        grams |= trigrams(piece)
    others = trigrams_of_text(f"{prefix} {suffix} e-posta adresim")
    return EmailCase(f"{prefix}{local}{at}{domain}{suffix}", frozenset(grams - others))


# ---------------------------------------------------------------------------------------------
# Task 4.5: read-back words, booking phrases next to keywords, mixed transcripts

READBACK_WORDS: Final = ("Aldım.", "Anladım.", "Yazdım.", "Bir saniye.", "tamam")

BOOKING_PHRASES: Final = (
    "5 Kasım saat 14:00",
    "yarın saat üçte",
    "Salı günü saat 10.30 uygun mu?",
    "05.03.2027 tarihinde randevu olsun",
    "on beş Kasım saat on dörtte",
    "Randevu için 12 Kasım Perşembe saat 16:00 olsun, teşekkürler.",
    "Perşembe 14.00, 15.00 ve 16.00 boş.",
    "10, 11, 12, 13 Kasım uygun",
    "11 3 2027 saat 14",
    "Cuma günü saat 10:00 olsun",
    "7 Kasım, o gün saat 15:00",
)
# One sentence per keyword family; none holds a digit, an address, an e-mail or a name.
KEYWORD_SENTENCES: Final = (
    "Telefon numaranızı aldım.",
    "Telefonunuz kayıtlı mı?",
    "Numaranız sistemde var.",
    "Kartınızla ödeme yapabilirsiniz.",
    "Kart bilgisi gerekmiyor.",
    "Adresinizi teyit ettim.",
    "Mail ile bilgi göndereceğiz.",
    "Kızımın doğum günü yaklaşıyor,",
    "Doğum günü partisi var,",
    "Sokakta yürürken aradım,",
    "Bu sokak çok kalabalık,",
    "Bu cadde çok kalabalık,",
    "Apartmandayım şu an,",
    "Mahallemizdeki şube için",
    "Plakanızı söyler misiniz?",
)
_FILLER_SENTENCES: Final = ("Tamam, anladım.", "Evet, şimdi bakıyorum.", "Peki, teşekkürler.")
_WRITTEN_GAPS: Final = (" ", "-", ".", " - ")


@st.composite
def booking_with_keyword(draw: st.DrawFn) -> tuple[str, str]:
    """`(text, phrase)`: a booking phrase and a keyword sentence in either order."""
    phrase = draw(st.sampled_from(BOOKING_PHRASES))
    sentence = draw(st.sampled_from(KEYWORD_SENTENCES))
    first, second = (phrase, sentence) if draw(st.booleans()) else (sentence, phrase)
    return f"{first} {second}", phrase


@st.composite
def _number_segment(draw: st.DrawFn) -> str:
    kind = draw(st.sampled_from(("phone", "tckn", "iban", "card")))
    if kind == "phone":
        digits, lead = draw(phone_digits()), "telefon numaram "
    elif kind == "tckn":
        digits, lead = draw(tckn_digits()), "kimlik numaram "
    elif kind == "iban":
        digits, lead = "TR" + draw(tr_iban_digits()), "iban "
    else:
        digits, lead = "4111111111111111", "kart numaram "
    sizes = draw(group_sizes(len(digits), 2, 4))
    gap = draw(st.sampled_from(_WRITTEN_GAPS))
    return lead + gap.join(split_digits(digits, sizes))


@st.composite
def _name_segment(draw: st.DrawFn) -> str:
    return f"Adım {draw(name_words())} {draw(name_words())}."


@st.composite
def mixed_transcript(draw: st.DrawFn) -> str:
    """Several independent segments (numbers, e-mails, bookings, names, plain talk), joined."""
    segments = st.one_of(
        _number_segment(),
        _name_segment(),
        spoken_email_case().map(lambda case: case.text),
        written_email_case().map(lambda case: case.text),
        booking_with_keyword().map(lambda pair: pair[0]),
        st.sampled_from(_FILLER_SENTENCES),
        st.lists(plain_words(), min_size=1, max_size=6).map(" ".join),
        st.sampled_from(
            (
                "Doğum tarihim 15.03.1985.",
                "Evim Gül Mahallesi Papatya Sokak No 5 daire 3.",
                "Aracımın plakası 34 ABC 123.",
            )
        ),
    )
    return " ".join(draw(st.lists(segments, min_size=1, max_size=5)))
