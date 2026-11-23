"""The acme seed cleans, masks and verifies a transcript with its own language's pack (pure)."""

import pytest

from voxrelay import seed
from voxrelay.pii.lang import LanguagePack
from voxrelay.pii.masker import MaskedTranscript, mask_source, verify_masked
from voxrelay.stt.clean import SourceText, source_text
from voxrelay.stt.model import Segment, Transcript

YEAR = 2026
# Fictional: a 555 test number, spoken.
ENGLISH_TEXT = "Hello. Please call me back on two one two, five five five, oh one four seven."


def _transcript(text: str, language: str) -> Transcript:
    return Transcript(
        text=text,
        segments=(Segment(start_s=0.0, end_s=1.0, text=text),),
        language=language,
        duration_s=1.0,
    )


@pytest.mark.parametrize(("language", "code"), [("tr", "tr"), ("en", "en"), ("en-GB", "en")])
def test_one_pack_of_the_transcripts_language_cleans_masks_and_verifies(
    monkeypatch: pytest.MonkeyPatch, language: str, code: str
) -> None:
    seen: list[tuple[str, str]] = []

    def spy_source(transcript: Transcript, *, language: str) -> SourceText:
        seen.append(("clean", language))
        return source_text(transcript, language=language)

    def spy_mask(
        source: SourceText,
        names: tuple[str, ...],
        *,
        reference_year: int | None = None,
        pack: LanguagePack,
    ) -> MaskedTranscript:
        seen.append(("mask", pack.code))
        return mask_source(source, names, reference_year=reference_year, pack=pack)

    def spy_verify(text: str, year: int | None = None, *, pack: LanguagePack) -> None:
        seen.append(("verify", pack.code))
        verify_masked(text, year, pack=pack)

    monkeypatch.setattr(seed, "source_text", spy_source)
    monkeypatch.setattr(seed, "mask_source", spy_mask)
    monkeypatch.setattr(seed, "verify_masked", spy_verify)

    seed._masked_seed(_transcript("Merhaba.", language), (), YEAR)

    assert seen == [("clean", language), ("mask", code), ("verify", code)]


def test_an_english_seed_transcript_gets_the_english_rules() -> None:
    masked = seed._masked_seed(_transcript(ENGLISH_TEXT, "en"), (), YEAR)

    assert "[PHONE]" in masked.text
    assert "five five five" not in masked.text
