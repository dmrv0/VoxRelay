"""Task 4.5 (M8 to M10, M13, L15 to L18): calendar names, e-mail budgets, folding, keywords.

Synthetic strings only.
"""

import os
import subprocess
import sys
import unicodedata

import pytest

from tests.support import REPO_ROOT
from voxrelay.pii.lang.tr.names import find_patterns, name_spans
from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import mask_text, verify_masked
from voxrelay.pii.model import Detector, PiiType
from voxrelay.pii.normalize import CF_CHARS

# ---------------------------------------------------------------------------------------------
# M8: a calendar word the LLM names is a name only next to a title or another name part


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("Kasım'da gelir misiniz? Kasım ayında olur", ["Kasım"]),
        ("Cuma uygun", ["Cuma"]),
        ("Pazartesi gelin, Salı da olur", ["Pazartesi", "Salı"]),
        ("Mart ortasında arayın, Nisan'da da olur", ["Mart", "Nisan"]),
    ],
)
def test_calendar_word_named_by_the_llm_is_kept_without_a_title_or_name_part(
    text: str, names: list[str]
) -> None:
    assert mask_text(text, names, pack=TURKISH).text == text


@pytest.mark.parametrize(
    ("text", "names", "expected"),
    [
        ("Sayın Kasım aradı", ["Kasım"], "Sayın [NAME] aradı"),
        ("Cuma Bey geldi", ["Cuma"], "[NAME] Bey geldi"),
        ("Kasım Yılmaz geldi", ["Kasım", "Yılmaz"], "[NAME] [NAME] geldi"),
        ("Ahmet Cuma geldi", ["Ahmet", "Cuma"], "[NAME] [NAME] geldi"),
    ],
)
def test_calendar_word_next_to_a_title_or_a_name_part_is_masked(
    text: str, names: list[str], expected: str
) -> None:
    assert mask_text(text, names, pack=TURKISH).text == expected


# ---------------------------------------------------------------------------------------------
# M9: joiners and spelled letters do not eat the local-part budget


@pytest.mark.parametrize(
    "text",
    [
        "mail adresim ahmet alt çizgi kaya seksen beş at gmail nokta com",
        "a h m e t at gmail nokta com",
        "ahmet nokta kaya tire yılmaz seksen beş at gmail nokta com",
        "a h m e t k a y a at gmail nokta com",
    ],
)
def test_joiners_and_spelled_letters_stay_inside_the_local_part(text: str) -> None:
    masked = mask_text(text, pack=TURKISH).text

    assert masked in {"[EMAIL]", "mail adresim [EMAIL]"}


def test_local_part_is_capped_by_sixty_four_characters() -> None:
    words = " ".join(["abcdefghij"] * 9)

    masked = mask_text(f"{words} at gmail nokta com", pack=TURKISH).text

    assert masked.endswith("[EMAIL]")
    assert 0 < masked.count("abcdefghij") < 9  # noqa: PLR2004


# ---------------------------------------------------------------------------------------------
# M10: `nokta` near a keyword is not an address by itself


@pytest.mark.parametrize(
    "text",
    [
        "adresime gönderin, en önemli nokta bu",
        "Şuna dikkat et bu nokta önemli.",
        "mail attım ama gelmedi. tamam mı",
        "mail gönderdim ama nokta önemli değil",
        "bu işaret et nokta kelimesi",
        "adres bilgisi tamam. nokta atışı yaptınız",
    ],
)
def test_ordinary_sentences_with_nokta_are_untouched(text: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == text
    verify_masked(text, pack=TURKISH)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail adresim ahmet gmail nokta com", "mail adresim [EMAIL]"),
        ("ahmet at gmail nokta com", "[EMAIL]"),
        ("e-posta ahmet at şirket nokta tr", "e-posta [EMAIL]"),
        ("ahmet et gmail nokta çok nokta site", "[EMAIL]"),
    ],
)
def test_a_marker_or_keyword_with_a_tld_like_word_or_two_labels_still_counts(
    text: str, expected: str
) -> None:
    assert mask_text(text, pack=TURKISH).text == expected


# ---------------------------------------------------------------------------------------------
# M13: marker + mail keyword, no TLD


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("mail adresim dmrv0 at gmail", "mail adresim [EMAIL]"),
        ("mail adresim dmrv0 et işareti gmail", "mail adresim [EMAIL]"),
        ("dmrv0 @ gmail", "[EMAIL]"),
        ("dmrv0@gmail", "[EMAIL]"),
        ("e-posta adresim ahmet kaya kuyruklu a gmail, tamam", "e-posta adresim [EMAIL], tamam"),
    ],
)
def test_marker_with_a_mail_keyword_masks_local_part_and_label_without_tld(
    text: str, expected: str
) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == expected
    assert PiiType.EMAIL in {e.type for e in masked.entities}


@pytest.mark.parametrize(
    "text",
    [
        "ahmet at gmail",
        "bana at yarın saat 14:00",
        "mail at 5 Kasım saat 14:00",
        "bana mail at yarın saat 14:00 olsun",
    ],
)
def test_at_without_a_mail_keyword_or_with_a_date_label_is_untouched(text: str) -> None:
    assert mask_text(text, pack=TURKISH).text == text


# ---------------------------------------------------------------------------------------------
# L15: a huge token is processed in bounded time by every detector

TIMING_CHILD = """
import sys, time
from voxrelay.pii.lang.tr.context import context_spans
from voxrelay.pii.lang.tr.kinds import kind_spans
from voxrelay.pii.lang.tr.names import find_patterns, name_spans, usable_names
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.lang.tr.residual import has_email_residue
from voxrelay.pii.masker import deterministic_spans, mask_text, verify_masked

targets = {
    "find_patterns": find_patterns,
    "kind_spans": lambda t: kind_spans(t, ()),
    "context_spans": lambda t: context_spans(t, (), ()),
    "name_spans": lambda t: name_spans(t, ["Ahmet"], "llm", exclude=()),
    "usable_names": lambda t: usable_names([t]),
    "deterministic_spans": lambda t: deterministic_spans(t, pack=TURKISH),
    "mask_text": lambda t: mask_text(t, pack=TURKISH),
    "verify_masked": lambda t: verify_masked(t, pack=TURKISH),
    "has_email_residue": has_email_residue,
}
unit, repeat, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]


def best(count, runs):
    # CPU time of the child, the best of a few runs: a loaded machine does not fail the test
    times = []
    for _ in range(runs):
        started = time.process_time()
        targets[name](unit * count)
        times.append(time.process_time() - started)
    return min(times)


print(best(repeat // 2, 2), best(repeat, 3))
"""
TOKEN = 100_000
LIMIT_S = 2.0
DOUBLING = 3.0
FLOOR_S = 0.1  # below this a ratio is noise
TIMING_TARGETS = (
    "find_patterns",
    "kind_spans",
    "context_spans",
    "name_spans",
    "usable_names",
    "deterministic_spans",
    "mask_text",
    "verify_masked",
    "has_email_residue",
)


@pytest.mark.parametrize("target", TIMING_TARGETS)
@pytest.mark.parametrize("unit", ["a", "ç", "Ab"])
def test_a_huge_letter_token_is_processed_in_under_a_second(target: str, unit: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    try:
        done = subprocess.run(  # noqa: S603 - fixed argv, own interpreter
            [sys.executable, "-c", TIMING_CHILD, unit, str(TOKEN // len(unit)), target],
            capture_output=True,
            text=True,
            timeout=8.0,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"{target} did not finish in 8 s")

    assert done.returncode == 0, done.stderr[-300:]
    half, full = (float(value) for value in done.stdout.split())
    assert full < LIMIT_S
    assert full < DOUBLING * max(half, FLOOR_S)  # twice the text, at most about twice the time


def test_hanim_pattern_does_not_rescan_every_letter() -> None:
    assert find_patterns("a" * 50_000 + " Hanım").strong == ()


# ---------------------------------------------------------------------------------------------
# L16: every format character is dropped from the detection copy


# Built with chr(): an invisible character in the source would be unreadable (and linted).
FORMAT_CHARS = [chr(code) for code in (0x2060, 0x200E, 0x200F, 0x00AD, 0x202A, 0x2066)]
NAME_SPLITTERS = [chr(code) for code in (0x200B, 0x2060, 0x00AD, 0x200D)]


def _all_cf() -> set[str]:
    return {
        chr(code) for code in range(sys.maxunicode + 1) if unicodedata.category(chr(code)) == "Cf"
    }


def test_the_format_character_class_is_every_unicode_cf_character() -> None:
    assert set(CF_CHARS) == _all_cf()


@pytest.mark.parametrize("char", FORMAT_CHARS)
def test_format_characters_inside_a_number_are_ignored(char: str) -> None:
    text = f"telefon numaram 0532{char} 123{char} 45 6{char}7"

    assert normalize_numbers(text).text == "telefon numaram 0532 123 45 67"
    assert mask_text(text, pack=TURKISH).text == "telefon numaram [PHONE]"


# ---------------------------------------------------------------------------------------------
# L17: names match on the same folded copy, zero-width characters dropped


@pytest.mark.parametrize("char", NAME_SPLITTERS)
def test_a_name_split_by_a_format_character_is_still_masked_whole(char: str) -> None:
    text = f"Ayş{char}e geldi, dosya Ay{char}şe'ye gitti."

    masked = mask_text(text, ["Ayşe"], pack=TURKISH).text

    assert masked == "[NAME] geldi, dosya [NAME]'ye gitti."


def test_name_spans_map_back_to_the_raw_offsets() -> None:
    text = f"x Ay{chr(0x200B)}şe y"

    spans = name_spans(text, ["Ayşe"], Detector.LLM, exclude=())

    assert [(s.start, s.end) for s in spans] == [(2, 7)]


# ---------------------------------------------------------------------------------------------
# L18: keywords are whole words with Turkish suffixes, not prefixes


@pytest.mark.parametrize(
    "word",
    ["kartal", "cephe", "hesapladım", "numaralandırma", "telefonsuz", "kartvizit", "ibanez"],
)
def test_words_that_only_start_like_a_keyword_do_not_trigger(word: str) -> None:
    text = f"{word} 1234567 tamam"

    assert mask_text(text, pack=TURKISH).text == text


@pytest.mark.parametrize(
    "word",
    [
        "kartım",
        "kartımın",
        "kartlarım",
        "kartta",
        "Kart",
        "kartı",
        "hesabım",
        "hesapta",
        "hesaplar",
        "telefonum",
        "telefonunuz",
        "telefonumdan",
        "numaram",
        "numaranız",
        "numaranızı",
        "numarası",
        "cebim",
        "cep",
        "ibanım",
        "kimliğim",
        "kimlik",
        "TC",
        "gsm",
    ],
)
def test_keywords_with_turkish_suffixes_still_trigger(word: str) -> None:
    assert mask_text(f"{word} 1234567 tamam", pack=TURKISH).text == f"{word} [NUMBER] tamam"
