"""Task 4.1: number scan, windows, spoken e-mail and validated detection (pure, synthetic)."""

import pytest

from tests.support import imported_roots
from voxrelay.pii.lang.tr import detect
from voxrelay.pii.lang.tr.detect import DigitRun, detect_emails, detect_validated, scan_numbers
from voxrelay.pii.model import Detector, PiiType, Span

SPOKEN_IBAN = (
    "te re otuz üç sıfır sıfır sıfır altı bir sıfır sıfır beş on dokuz yetmiş sekiz "
    "altmış dört elli yedi seksen dört on üç yirmi altı"
)
SPOKEN_TCKN = "bir sıfır sıfır sıfır sıfır sıfır sıfır sıfır bir dört altı"
PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}
IBAN_DIGITS = 24


def _span(start: int, end: int, kind: PiiType, detector: Detector) -> Span:
    return Span(start, end, kind, detector)


def test_span_validation_and_ordering() -> None:
    with pytest.raises(ValueError, match="invalid span"):
        Span(3, 3, PiiType.NAME, Detector.PATTERN)
    with pytest.raises(ValueError, match="invalid span"):
        Span(-1, 3, PiiType.NAME, Detector.PATTERN)
    first = Span(0, 2, PiiType.PHONE, Detector.REGEX)
    second = Span(1, 2, PiiType.PHONE, Detector.REGEX)
    assert sorted([second, first]) == [first, second]


def test_enum_values_are_the_stored_ones() -> None:
    assert {member.value for member in PiiType} == {
        "NAME",
        "PHONE",
        "EMAIL",
        "TCKN",
        "CARD",
        "IBAN",
        "NUMBER",
        "PLATE",
        "DOB",
        "ADDRESS",
        "SSN",
        "NINO",
        "POSTCODE",
    }
    assert {member.value for member in Detector} == {
        "tckn_checksum",
        "luhn",
        "iban_mod97",
        "regex",
        "context",
        "llm",
        "pattern",
    }


def test_detect_written_numbers() -> None:
    text = "TC 10000000146, kart 4111 1111 1111 1111, tel 0532 123 45 67"

    scan = scan_numbers(text)

    assert scan.validated == (
        _span(3, 14, PiiType.TCKN, Detector.TCKN_CHECKSUM),
        _span(21, 40, PiiType.CARD, Detector.LUHN),
        _span(46, 60, PiiType.PHONE, Detector.REGEX),
    )
    assert scan.leftovers == ()
    assert detect_validated(text) == scan.validated


def test_spelled_out_tckn() -> None:
    (span,) = detect_validated(SPOKEN_TCKN)

    assert span == _span(0, len(SPOKEN_TCKN), PiiType.TCKN, Detector.TCKN_CHECKSUM)


def test_spelled_out_iban() -> None:
    (span,) = detect_validated(SPOKEN_IBAN)

    assert span == _span(0, len(SPOKEN_IBAN), PiiType.IBAN, Detector.IBAN_MOD97)


def test_written_iban_span_includes_prefix() -> None:
    plain = "IBAN TR33 0006 1005 1978 6457 8413 26"
    dotted = "IBAN: T.R. 33 0006 1005 1978 6457 8413 26"

    assert detect_validated(plain) == (_span(5, 37, PiiType.IBAN, Detector.IBAN_MOD97),)
    (span,) = detect_validated(dotted)
    assert (span.type, span.start, span.end) == (PiiType.IBAN, 6, len(dotted))


@pytest.mark.parametrize(
    "phone",
    [
        "+90 532 123 45 67",
        "(0532) 123-45-67",
        "0 532 123 45 67",
        "0532.123.45.67",
        "0532, 123, 45, 67",
        "05321234567",
        "532 123 45 67",
        "0212 345 67 89",
    ],
)
def test_phone_forms(phone: str) -> None:
    assert detect_validated(phone) == (_span(0, len(phone), PiiType.PHONE, Detector.REGEX),)


def test_two_numbers_joined_by_comma_are_split() -> None:
    assert detect_validated("10000000146, 0532 123 45 67") == (
        _span(0, 11, PiiType.TCKN, Detector.TCKN_CHECKSUM),
        _span(13, 27, PiiType.PHONE, Detector.REGEX),
    )


def test_windows_pick_leftmost_longest() -> None:
    first = scan_numbers("1 0532 123 45 67")
    second = scan_numbers("0532 123 45 67 bir de")

    assert first.validated == (_span(2, 16, PiiType.PHONE, Detector.REGEX),)
    assert [(run.start, run.end) for run in first.leftovers] == [(0, 1)]
    assert second.validated == (_span(0, 14, PiiType.PHONE, Detector.REGEX),)
    assert [(run.start, run.end) for run in second.leftovers] == [(15, 18)]


@pytest.mark.parametrize(
    ("text", "digit_count"),
    [
        ("10000000145", 11),
        ("4111 1111 1111 1112", 16),
        ("TR34 0006 1005 1978 6457 8413 26", IBAN_DIGITS),
        ("0632 123 45 67", 11),
        ("2123456789", 10),
    ],
)
def test_near_misses_become_leftovers(text: str, digit_count: int) -> None:
    scan = scan_numbers(text)

    assert scan.validated == ()
    (leftover,) = scan.leftovers
    assert len(leftover.digits) == digit_count


@pytest.mark.parametrize(
    "text",
    [
        "saat 14:30",
        "05.03.2027",
        "1.500 TL",
        "sipariş 48213",
        "on kişi",
        "saat üçte",
    ],
)
def test_short_numbers_and_times_untouched(text: str) -> None:
    assert scan_numbers(text).validated == ()
    assert detect_validated(text) == ()


def test_time_stays_two_runs() -> None:
    scan = scan_numbers("saat 14:30")

    assert [(run.start, run.end) for run in scan.leftovers] == [(5, 7), (8, 10)]


def test_emails_written_and_spoken() -> None:
    written = "yaz: zeynep.kaya@example.com"
    spoken = "zeynep nokta kaya et işareti example nokta com"
    short = "zeynep et example nokta com nokta tr"
    inline = "e-posta adresim zeynep at gmail nokta com"

    assert detect_emails(written) == (_span(5, 28, PiiType.EMAIL, Detector.REGEX),)
    assert detect_emails(spoken) == (_span(0, len(spoken), PiiType.EMAIL, Detector.REGEX),)
    assert detect_emails(short) == (_span(0, len(short), PiiType.EMAIL, Detector.REGEX),)
    assert detect_emails(inline) == (_span(16, len(inline), PiiType.EMAIL, Detector.REGEX),)


@pytest.mark.parametrize(
    "text", ["et işareti", "zeynep et example", "saat beş nokta otuz", "bir et yemeği"]
)
def test_email_near_misses(text: str) -> None:
    assert detect_emails(text) == ()
    assert all(span.type is not PiiType.EMAIL for span in detect_validated(text))


def test_email_wins_over_digits() -> None:
    text = "zeynep05321234567@example.com"

    assert detect_validated(text) == (_span(0, len(text), PiiType.EMAIL, Detector.REGEX),)


def test_email_and_number_in_one_text_are_both_found() -> None:
    text = "mail a@b.co tel 0532 123 45 67"

    assert [span.type for span in detect_validated(text)] == [PiiType.EMAIL, PiiType.PHONE]


def test_unicode_digits_are_runs() -> None:
    """Task 4.4 (M6): flipped from `test_unicode_digits_are_not_runs`, which pinned a leak."""
    number = "".join(chr(0x660 + int(char)) for char in "05321234567")

    scan = scan_numbers(number)

    assert scan.validated == (_span(0, 11, PiiType.PHONE, Detector.REGEX),)
    assert scan.leftovers == ()
    assert detect_validated(number) == scan.validated


def test_reprs_hide_digits() -> None:
    text = "no 10000000145 ve 0632 123 45 67"

    assert "123456" not in repr(DigitRun(0, 6, "123456"))
    scan_repr = repr(scan_numbers(text))
    assert "10000000145" not in scan_repr
    assert "06321234567" not in scan_repr


def test_detect_module_is_pure() -> None:
    assert not (imported_roots(detect) & PURE_FORBIDDEN)
