"""Task 4.4 (H1): e-mails in partial, spoken or Unicode form must be masked; look-alikes must not.

Synthetic strings only. The properties are written against the brief's rule (one domain-anchored
detector, no provider or TLD list), not against any particular implementation.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.pii_gen import (
    EmailCase,
    plain_words,
    spoken_email_case,
    written_email_case,
)
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import MaskIncomplete, deterministic_spans, mask_text, verify_masked
from voxrelay.pii.model import PiiType
from voxrelay.pii.validators import EMAIL_RE


def _assert_masked(case: EmailCase) -> None:
    masked = mask_text(case.text, pack=TURKISH)

    assert case.leaked(masked.text) == []
    assert PiiType.EMAIL in {entity.type for entity in masked.entities}
    assert mask_text(masked.text, pack=TURKISH).text == masked.text
    verify_masked(masked.text, pack=TURKISH)


@given(spoken_email_case())
def test_spoken_and_partial_emails_are_masked(case: EmailCase) -> None:
    _assert_masked(case)


@given(written_email_case())
def test_written_unicode_emails_are_masked(case: EmailCase) -> None:
    _assert_masked(case)


@pytest.mark.parametrize(
    "text",
    [
        "ahmet at gmail.com",
        "ahmet et işareti gmail.com",
        "ahmet @ gmail . com",
        "ahmet et y nokta ai",
        "ahmet.kaya@şirket.com.tr",
        "ayşe.yılmaz@gmail.com",
        "ahmet et şirket nokta com.tr",
        "ahmet seksen beş at gmail nokta com",
        "ahmet kuyruklu a şirket nokta com nokta tr",
        "ahmet at işareti gmail nokta com",
    ],
)
def test_brief_leak_forms_become_one_email(text: str) -> None:
    assert mask_text(text, pack=TURKISH).text == "[EMAIL]"


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("mail adresim ayşe yılmaz 85.gmail.com", "mail adresim"),
        ("e-posta adresim ahmet 1985 at gmail nokta com", "e-posta adresim"),
        ("mail ahmet kaya gmail nokta com", "mail"),
    ],
)
def test_real_forms_without_full_markers(text: str, kept: str) -> None:
    masked = mask_text(text, pack=TURKISH).text

    assert masked.startswith(kept)
    assert "[EMAIL]" in masked
    for leaked in ("gmail", "ahmet", "kaya", "ayşe", "yılmaz", "1985", "85"):
        assert leaked not in masked


def test_glued_local_part_and_domain_without_marker_or_keyword() -> None:
    masked = mask_text("ayşe yılmaz 85.gmail.com", pack=TURKISH).text

    assert masked == "[EMAIL]"


def test_no_tld_remainder_after_the_placeholder() -> None:
    masked = mask_text("ahmet et şirket nokta com.tr gönderin", pack=TURKISH).text

    assert masked == "[EMAIL] gönderin"


def test_marker_with_a_space_only_domain() -> None:
    # Task 4.4 (main-session ruling 4): the xfail is a real test; the fallback needs an explicit
    # marker and a common final TLD word.
    assert mask_text("ahmet et gmail com", pack=TURKISH).text == "[EMAIL]"


@pytest.mark.parametrize(
    "text",
    [
        "Toplantı 10.30 gibi başlar.",
        "saat 14.00 olsun lütfen.",
        "1.500 lira tutuyor.",
        "Dr. Mehmet geldi.",
        "Randevu vs. gelin.",
        "Tamam. Com daha sonra.",
        "Peki. Sonra gelirim.",
        "Evet. Ürün hazır.",
        "bir et yemeği yedik",
        "saat beş nokta otuz gibi",
    ],
)
def test_email_look_alikes_stay_byte_identical(text: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == text
    assert masked.entities == ()
    assert deterministic_spans(text, pack=TURKISH) == ()


_SAFE = ("merhaba", "tamam", "sonra", "şimdi", "gelirim", "dosya", "ürün", "fatura", "peki")
_SAFE_SEPS = (". ", ", ", " ", "! ", "? ", ".. ")


@given(
    st.lists(
        st.tuples(st.sampled_from(_SAFE), st.sampled_from(_SAFE_SEPS)), min_size=2, max_size=12
    ),
    st.lists(plain_words(3, 6), max_size=3),
)
def test_domain_shaped_noise_without_marker_or_keyword_is_untouched(
    parts: list[tuple[str, str]], extra: list[str]
) -> None:
    words = [*parts, *((word, ". ") for word in extra)]
    text = "".join(word + sep for word, sep in words).strip()

    assert mask_text(text, pack=TURKISH).text == text


def test_email_regex_is_unicode_aware_and_tolerates_spaced_dots() -> None:
    for text in ("ayşe.yılmaz@gmail.com", "ahmet@şirket.com.tr", "x @ gmail . com", "x@gmail. com"):
        match = EMAIL_RE.search(text)
        assert match is not None
        assert match.group() == text


def test_verify_masked_fails_closed_on_a_domain_near_a_mail_keyword() -> None:
    with pytest.raises(MaskIncomplete) as excinfo:
        verify_masked("mail adresim gmail nokta com", pack=TURKISH)
    assert str(excinfo.value) == "mask_incomplete"


def test_verify_masked_accepts_placeholders_and_plain_text() -> None:
    verify_masked("mail adresim [EMAIL] tamam, saat 10.30 uygun, 1.500 lira.", pack=TURKISH)
