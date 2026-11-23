"""`mask_with_packs`: masking one text with several packs to a shared fixed point (pure)."""

import pytest
from hypothesis import given

from tests.mask_data import SYNTH, SYNTH_MASKED
from tests.pii_gen import mixed_transcript
from voxrelay.pii import masker
from voxrelay.pii.lang import LanguagePack
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import (
    MAX_ROUNDS,
    Masked,
    MaskIncomplete,
    mask_text,
    mask_with_packs,
    single_pass_spans,
    verify_masked,
)
from voxrelay.pii.model import Detector, PiiType, Span

YEAR = 2026
BOTH = (TURKISH, ENGLISH)
# Turkish masks nothing, English masks the spoken digits as a phone; the Turkish rules then see
# `gmail nokta com` next to the placeholder as an e-mail: only a second round masks it.
TURKISH_AFTER_ENGLISH = "mail şunu söyledi 1 2 3 4 5 6 7 8 9 10 gmail nokta com"


def _turkish_only(text: str) -> str | None:
    """What the summary re-mask produced before English joined it; None if it failed."""
    masked = mask_text(text, (), reference_year=YEAR, pack=TURKISH).text
    try:
        verify_masked(masked, YEAR, pack=TURKISH)
    except MaskIncomplete:
        return None
    return masked


def test_a_value_one_pack_reveals_to_the_other_is_masked_in_a_second_round() -> None:
    masked = mask_with_packs(TURKISH_AFTER_ENGLISH, BOTH, reference_year=YEAR)

    assert "[PHONE]" in masked
    assert "[EMAIL]" in masked
    assert "gmail" not in masked
    for pack in BOTH:
        assert single_pass_spans(masked, YEAR, pack=pack) == ()


def test_the_turkish_synthetic_transcript_masks_as_with_turkish_alone() -> None:
    assert mask_with_packs(SYNTH, BOTH, reference_year=YEAR) == SYNTH_MASKED


@given(mixed_transcript())
def test_turkish_text_english_leaves_alone_masks_as_with_turkish_alone(text: str) -> None:
    turkish = _turkish_only(text)
    if turkish is None:
        return
    if mask_text(turkish, (), reference_year=YEAR, pack=ENGLISH).text != turkish:
        return  # English finds something: the sanctioned change

    assert mask_with_packs(text, BOTH, reference_year=YEAR) == turkish


def test_one_pack_is_its_mask_text_then_its_verify() -> None:
    text = "Telefonum 0532 123 45 67, tamam."

    assert mask_with_packs(text, (TURKISH,), reference_year=YEAR) == (
        mask_text(text, (), reference_year=YEAR, pack=TURKISH).text
    )


def test_packs_mask_in_order_and_every_pack_verifies(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def spy_mask(
        text: str, names: tuple[str, ...], *, reference_year: int | None, pack: LanguagePack
    ) -> Masked:
        calls.append(("mask", pack.code))
        return Masked(text, ())

    def spy_verify(text: str, year: int | None = None, *, pack: LanguagePack) -> None:
        calls.append(("verify", pack.code))

    monkeypatch.setattr(masker, "mask_text", spy_mask)
    monkeypatch.setattr(masker, "verify_masked", spy_verify)

    assert mask_with_packs("plain", BOTH, reference_year=YEAR) == "plain"
    assert calls == [("mask", "tr"), ("mask", "en"), ("verify", "tr"), ("verify", "en")]


def test_a_text_that_never_settles_is_incomplete(monkeypatch: pytest.MonkeyPatch) -> None:
    rounds: list[str] = []

    def keep_finding(text: str, year: int | None = None, *, pack: LanguagePack) -> tuple[Span, ...]:
        rounds.append(pack.code)
        return (Span(0, 1, PiiType.NUMBER, Detector.CONTEXT),)

    monkeypatch.setattr(masker, "mask_text", lambda text, names, **_: Masked(text, ()))
    monkeypatch.setattr(masker, "single_pass_spans", keep_finding)

    with pytest.raises(MaskIncomplete):
        mask_with_packs("plain", BOTH, reference_year=YEAR)
    assert rounds == ["tr"] * MAX_ROUNDS  # the first pack's finding ends each round's check


def test_a_failed_verify_is_incomplete(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(text: str, year: int | None = None, *, pack: LanguagePack) -> None:
        raise MaskIncomplete

    monkeypatch.setattr(masker, "verify_masked", refuse)

    with pytest.raises(MaskIncomplete):
        mask_with_packs("plain", BOTH, reference_year=YEAR)


def test_no_pack_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one pack"):
        mask_with_packs("plain", (), reference_year=YEAR)
