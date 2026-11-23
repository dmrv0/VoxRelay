"""Task 4.1 builder edge tests: window cap, overlapping e-mails, placeholders (pure)."""

from voxrelay.pii.lang.tr.detect import detect_emails, scan_numbers
from voxrelay.pii.model import PiiType, placeholder

TOTAL_DIGITS = 40


def test_long_digit_run_is_capped_and_stays_leftover() -> None:
    text = " ".join(["1234"] * 10)

    scan = scan_numbers(text)

    assert scan.validated == ()
    (leftover,) = scan.leftovers
    assert len(leftover.digits) == TOTAL_DIGITS


def test_written_and_spoken_emails_in_one_text() -> None:
    both = "zeynep@example.com zeynep et example nokta com"

    assert [(s.start, s.end) for s in detect_emails(both)] == [(0, 18), (19, 46)]


def test_written_email_then_spoken_domain_after_a_marker_are_two_spans() -> None:
    # Task 4.4 (H1): moved from "keep the leftmost" (0, 6). The spoken rule now accepts a marker
    # with a domain after it even when no local part can be walked (`a@b.co` is not one), so the
    # written address and the dictated domain are two spans; nothing is left unmasked.
    text = "a@b.co @ example nokta com"

    assert [(s.start, s.end, s.type) for s in detect_emails(text)] == [
        (0, 6, PiiType.EMAIL),
        (7, 26, PiiType.EMAIL),
    ]


def test_placeholder_text() -> None:
    assert placeholder(PiiType.PHONE) == "[PHONE]"
    assert placeholder(PiiType.NAME) == "[NAME]"
