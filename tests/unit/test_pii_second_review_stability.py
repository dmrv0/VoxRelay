"""Task 4.5 (H1 to H4): stable windows, e-mail/number overlaps, comma dictation, read-back words.

Synthetic strings only. Every repro of the second review is a case here.
"""

import itertools

import pytest
from hypothesis import given
from hypothesis import strategies as st

import voxrelay.pii.masker as masker_module
from tests.pii_gen import (
    READBACK_WORDS,
    digit_streams,
    group_sizes,
    mixed_transcript,
    phone_digits,
    split_digits,
)
from voxrelay.pii.lang import LanguagePack
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.lang.tr.residual import has_email_residue
from voxrelay.pii.masker import MaskIncomplete, mask_text, verify_masked
from voxrelay.pii.model import Detector, PiiType, Span

# ---------------------------------------------------------------------------------------------
# H1: the first pass must see what the second would


def _stable(masked: str) -> None:
    assert mask_text(masked, pack=TURKISH).text == masked
    verify_masked(masked, pack=TURKISH)


def test_number_after_a_long_dictated_phone_is_masked_in_the_first_pass() -> None:
    text = (
        "telefon numaram sıfır beş yüz otuz iki yüz on iki otuz dört elli altı. Sonra bir de "
        "şunu söyleyeyim sipariş kodum 1234567 idi."
    )

    masked = mask_text(text, pack=TURKISH).text

    assert "1234567" not in masked
    assert masked.startswith("telefon numaram [PHONE].")
    _stable(masked)


def test_domain_after_a_long_spoken_address_is_stable() -> None:
    text = (
        "mail adresim ahmet kaya at gmail nokta com. bir iki üç dört beş altı yedi sekiz dokuz "
        "on bu nokta önemli"
    )

    masked = mask_text(text, pack=TURKISH).text

    for leaked in ("ahmet", "kaya", "gmail"):
        assert leaked not in masked
    assert masked.startswith("mail adresim [EMAIL]")
    _stable(masked)


def test_a_placeholder_is_never_a_keyword_itself() -> None:
    assert (
        mask_text("[EMAIL] 1234567 [IBAN] 7654321", pack=TURKISH).text
        == "[EMAIL] 1234567 [IBAN] 7654321"
    )


def _staged(monkeypatch: pytest.MonkeyPatch, answers: list[tuple[Span, ...]]) -> list[str]:
    """Make `single_pass_spans` answer from `answers` in turn (then nothing); return its inputs."""
    calls: list[str] = []

    def answer(text: str, _year: int | None = None, *, pack: LanguagePack) -> tuple[Span, ...]:
        assert pack is TURKISH
        calls.append(text)
        return answers[len(calls) - 1] if len(calls) <= len(answers) else ()

    monkeypatch.setattr(masker_module, "single_pass_spans", answer)
    return calls


def test_mask_text_repeats_detection_on_the_masked_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """A change only the second round sees is mapped back to the source and folded in."""
    first = Span(0, 3, PiiType.NUMBER, Detector.CONTEXT)
    late = Span(9, 12, PiiType.NUMBER, Detector.CONTEXT)  # `abc` in `[NUMBER] abc`
    calls = _staged(monkeypatch, [(first,), (late,)])

    assert mask_text("123 abc", pack=TURKISH).text == "[NUMBER] [NUMBER]"
    assert calls == ["123 abc", "[NUMBER] abc", "[NUMBER] [NUMBER]"]


def test_a_span_inside_a_placeholder_widens_to_the_whole_entity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = Span(0, 3, PiiType.NUMBER, Detector.CONTEXT)
    inside = Span(1, 4, PiiType.EMAIL, Detector.REGEX)  # `NUM` of `[NUMBER] abc`
    calls = _staged(monkeypatch, [(first,), (inside,)])

    masked = mask_text("123 abc", pack=TURKISH)

    assert masked.text == "[EMAIL] abc"
    assert [(e.type, e.raw_start, e.raw_end) for e in masked.entities] == [(PiiType.EMAIL, 0, 3)]
    assert len(calls) == 3  # noqa: PLR2004


def test_a_second_round_that_adds_nothing_new_ends_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = Span(0, 3, PiiType.NUMBER, Detector.CONTEXT)
    again = Span(0, 8, PiiType.NUMBER, Detector.CONTEXT)  # the placeholder itself
    calls = _staged(monkeypatch, [(first,), (again,)])

    assert mask_text("123 abc", pack=TURKISH).text == "[NUMBER] abc"
    assert len(calls) == 2  # noqa: PLR2004


def test_a_fourth_change_is_mask_incomplete(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = itertools.count()

    def shifting(text: str, _year: int | None = None, *, pack: LanguagePack) -> tuple[Span, ...]:
        assert pack is TURKISH
        next(counter)
        at = text.find("x")
        return () if at < 0 else (Span(at, at + 1, PiiType.NUMBER, Detector.CONTEXT),)

    monkeypatch.setattr(masker_module, "single_pass_spans", shifting)

    with pytest.raises(MaskIncomplete):
        mask_text("x x x x x", pack=TURKISH)
    assert str(MaskIncomplete()) == "mask_incomplete"


@given(mixed_transcript())
def test_mixed_transcripts_are_idempotent_and_verified(text: str) -> None:
    masked = mask_text(text, reference_year=2027, pack=TURKISH).text

    assert mask_text(masked, reference_year=2027, pack=TURKISH).text == masked
    verify_masked(masked, 2027, pack=TURKISH)


# ---------------------------------------------------------------------------------------------
# H2: an e-mail overlapping a number is one e-mail over the union


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0532 212 34 56@gmail.com", "[EMAIL]"),
        ("kart 4111 1111 1111 1111.hotmail.com", "kart [EMAIL]"),
        ("mail 05321234567@gmail.com tamam", "mail [EMAIL] tamam"),
    ],
)
def test_number_partly_covered_by_an_email_does_not_leak(text: str, expected: str) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert masked.text == expected
    assert [e.type for e in masked.entities] == [PiiType.EMAIL]
    _stable(masked.text)


# ---------------------------------------------------------------------------------------------
# H3: comma-dictated e-mails, and the independent residual check


@pytest.mark.parametrize(
    "text",
    [
        "Mailim, Ahmet Kaya, et işareti, gmail, nokta, com.",
        "mail: ahmet kaya, gmail nokta com",
        "Mailim, ahmet, at, gmail, nokta, com",
        "e-posta adresim ahmet kaya, kuyruklu a, gmail, nokta, com.",
    ],
)
def test_comma_dictated_emails_are_masked(text: str) -> None:
    masked = mask_text(text, pack=TURKISH).text

    for leaked in ("ahmet", "Ahmet", "kaya", "Kaya", "gmail", "com"):
        assert leaked not in masked
    assert "[EMAIL]" in masked
    _stable(masked)


@pytest.mark.parametrize(
    "text",
    [
        "mail adresim ahmet kaya at gmail nokta com",
        "mailim ahmet.kaya@gmail.com",
        "e-posta ahmet et işareti şirket.com",
        "adres ahmet @ gmail",
        "mail adresim ahmet et gmail nokta com nokta tr",
    ],
)
def test_residue_check_flags_what_the_masker_must_never_leave(text: str) -> None:
    assert has_email_residue(text)


@pytest.mark.parametrize(
    "text",
    [
        "mail adresim [EMAIL].",
        "Şuna dikkat et bu nokta önemli.",
        "adresime gönderin, en önemli nokta bu",
        "en önemli nokta com ile ilgili değil",
        "mail attım ama gelmedi. tamam mı",
        "bu nokta com kelimesi",
        "mail adresim yok, telefon 5 Kasım saat 14.30",
        "randevu nokta tr",
    ],
)
def test_residue_check_stays_quiet_on_ordinary_sentences(text: str) -> None:
    assert not has_email_residue(text)


def test_verify_masked_uses_the_residue_check_not_the_detectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def nothing(text: str, _year: int | None = None, *, pack: LanguagePack) -> tuple[Span, ...]:
        assert pack is TURKISH
        calls.append(text)
        return ()

    monkeypatch.setattr(masker_module, "single_pass_spans", nothing)

    with pytest.raises(MaskIncomplete):
        verify_masked("mail adresim ahmet at gmail nokta com", pack=TURKISH)
    verify_masked("mail adresim [EMAIL]", pack=TURKISH)
    assert len(calls) == 2  # noqa: PLR2004


# ---------------------------------------------------------------------------------------------
# H4: a phone split by read-back words


@pytest.mark.parametrize(
    ("text", "leaked"),
    [
        ("numaranız? 532. Aldım. 212. Aldım. 34 56.", ("532", "212", "34", "56")),
        (
            "telefonum beş yüz otuz iki. Anladım. İki yüz on iki. Yazdım. Otuz dört elli altı",
            ("yüz", "otuz", "elli", "beş", "iki"),
        ),
        ("Telefon numaram 0532. Bir saniye. 212 34 56", ("0532", "212", "34", "56")),
    ],
)
def test_phone_split_by_read_back_words_is_masked(text: str, leaked: tuple[str, ...]) -> None:
    masked = mask_text(text, pack=TURKISH)

    assert PiiType.PHONE in {e.type for e in masked.entities}
    for word in leaked:
        assert word not in masked.text
    _stable(masked.text)


def test_read_back_words_around_a_time_or_a_date_are_never_joined() -> None:
    text = "Telefonunuzu aldım. Tamam. 5 Kasım. Evet. saat 14:00, 15:00 olur."

    assert mask_text(text, pack=TURKISH).text == text


def test_split_digits_that_do_not_validate_stay_untouched_without_a_number_shape() -> None:
    text = "telefon numaranız tamam. 12. Aldım. 34. Yazdım. 56."

    assert mask_text(text, pack=TURKISH).text == text


@given(
    phone_digits(),
    st.data(),
)
def test_phone_split_by_random_read_back_words_leaves_no_consecutive_digits(
    digits: str, data: st.DataObject
) -> None:
    sizes = data.draw(group_sizes(len(digits), 2, 4))
    groups = split_digits(digits, sizes)
    gaps = [data.draw(st.sampled_from(READBACK_WORDS)) for _ in groups[1:]]
    body = groups[0] + "".join(
        f" {gap} {group}" for gap, group in zip(gaps, groups[1:], strict=True)
    )

    result = mask_text(f"telefon numaram {body} teşekkürler", pack=TURKISH)
    masked = result.text

    grams = {digits[i : i + 2] for i in range(len(digits) - 1)}
    # Digits that also pass Luhn are a card number to the validators; either way they are gone.
    assert {e.type for e in result.entities} & {PiiType.PHONE, PiiType.CARD}
    assert not any(gram in stream for stream in digit_streams(masked) for gram in grams)
    _stable(masked)
