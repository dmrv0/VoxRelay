"""Task 4.2: dropping Whisper's hallucinated lines and building the source text (pure)."""

import pytest

from tests.support import imported_roots
from voxrelay.pii.lang import SUPPORTED, UnsupportedLanguage
from voxrelay.pii.text import en_casefold
from voxrelay.stt import clean
from voxrelay.stt.clean import (
    AVG_LOGPROB_MAX,
    HALLUCINATION_PHRASES,
    NO_SPEECH_PROB_MIN,
    SourceSegment,
    is_hallucination,
    phrase_key,
    source_text,
)
from voxrelay.stt.model import Segment, Transcript

PURE_FORBIDDEN = {"psycopg", "httpx", "os", "socket", "logging"}


def _segment(
    text: str,
    *,
    start: float = 0.0,
    end: float = 1.0,
    nsp: float | None = None,
    lp: float | None = None,
) -> Segment:
    return Segment(start_s=start, end_s=end, text=text, no_speech_prob=nsp, avg_logprob=lp)


def _transcript(*segments: Segment, text: str = "ignored when segments exist") -> Transcript:
    return Transcript(text=text, segments=segments, language="tr", duration_s=10.0)


def test_constants_follow_the_brief() -> None:
    assert NO_SPEECH_PROB_MIN == pytest.approx(0.6)
    assert AVG_LOGPROB_MAX == pytest.approx(-1.0)
    assert HALLUCINATION_PHRASES["tr"] == frozenset(
        {
            "altyazı mk",
            "izlediğiniz için teşekkürler",
            "izlediğiniz için teşekkür ederim",
            "abone olmayı unutmayın",
            "beğenmeyi ve abone olmayı unutmayın",
        }
    )


def test_known_phrases_are_dropped() -> None:
    transcript = _transcript(
        _segment("Merhaba.", start=0.0, end=1.0),
        _segment("Altyazı M.K.", start=1.0, end=2.0),
        _segment("İzlediğiniz için teşekkürler.", start=2.0, end=3.0),
        _segment("Görüşmek üzere.", start=3.0, end=4.5),
    )

    source = source_text(transcript, language="tr")

    assert source.text == "Merhaba. Görüşmek üzere."
    assert source.dropped == 2  # noqa: PLR2004
    assert source.segments == (
        SourceSegment(0.0, 1.0, 0, 8),
        SourceSegment(3.0, 4.5, 9, 24),
    )


@pytest.mark.parametrize(("nsp", "lp"), [(0.9, -1.5), (0.61, -1.01)])
def test_whisper_silence_rule_drops(nsp: float, lp: float) -> None:
    assert is_hallucination(_segment("Tamam.", nsp=nsp, lp=lp), "tr") is True


@pytest.mark.parametrize(
    ("nsp", "lp"), [(0.9, -0.2), (0.1, -1.5), (0.6, -1.0), (None, None), (0.9, None), (None, -2.0)]
)
def test_whisper_silence_rule_keeps(nsp: float | None, lp: float | None) -> None:
    assert is_hallucination(_segment("Tamam.", nsp=nsp, lp=lp), "tr") is False


def test_blank_segment_is_a_hallucination() -> None:
    assert is_hallucination(_segment("   "), "tr") is True
    assert is_hallucination(_segment(""), "tr") is True


@pytest.mark.parametrize("text", ["Altyazı: M.K.", "ALTYAZI M.K", "altyazı mk"])
def test_phrase_key_variants(text: str) -> None:
    assert phrase_key(text, "tr") == "altyazı mk"


def test_phrase_key_collapses_spaces_and_punctuation() -> None:
    assert (
        phrase_key("  İzlediğiniz   için,  teşekkürler! ", "tr") == "izlediğiniz için teşekkürler"
    )


def test_no_segments_uses_text() -> None:
    transcript = Transcript(text="  Merhaba  ", segments=(), language="tr", duration_s=3.0)

    source = source_text(transcript, language="tr")

    assert source.text == "Merhaba"
    assert source.segments == (SourceSegment(0.0, 3.0, 0, 7),)
    assert source.dropped == 0


def test_all_dropped_or_empty_gives_empty() -> None:
    only_noise = _transcript(_segment("Altyazı M.K."), _segment("Abone olmayı unutmayın."))
    empty = Transcript(text="", segments=(), language="tr", duration_s=3.0)

    for transcript in (only_noise, empty):
        source = source_text(transcript, language="tr")
        assert source.text == ""
        assert source.segments == ()
    assert source_text(only_noise, language="tr").dropped == 2  # noqa: PLR2004


def test_segments_are_stripped_and_joined_by_one_space() -> None:
    source = source_text(_transcript(_segment("  bir  "), _segment("iki\n")), language="tr")

    assert source.text == "bir iki"
    assert [(s.char_start, s.char_end) for s in source.segments] == [(0, 3), (4, 7)]


def test_source_text_repr_hides_text() -> None:
    assert "SENTETIKMARKERQX" not in repr(
        source_text(_transcript(_segment("SENTETIKMARKERQX")), language="tr")
    )


ENGLISH_ARTEFACTS = (
    "Thanks for watching!",
    "Thank you for watching.",
    "Please subscribe.",
    "Subtitles by the Amara.org community",
    "THANKS FOR WATCHING",
    "THANKS FOR WATCHİNG",  # a capital dotted I folds to `i`, never to `i` plus a combining dot
    "SUBTITLES BY THE AMARA.ORG COMMUNITY",
)


def test_english_phrases_are_on_the_english_list() -> None:
    assert HALLUCINATION_PHRASES["en"] >= {
        "thanks for watching",
        "thank you for watching",
        "please subscribe",
        "subtitles by the amaraorg community",
    }


@pytest.mark.parametrize("text", ["Thank you.", "Thank you", "THANK YOU!"])
def test_a_spoken_thank_you_is_kept_for_english(text: str) -> None:
    assert "thank you" not in HALLUCINATION_PHRASES["en"]
    assert is_hallucination(_segment(text), "en") is False


def test_english_phrase_key_uses_the_english_fold() -> None:
    assert phrase_key("WATCHİNG", "en") == en_casefold("WATCHİNG") == "watching"


def test_every_supported_language_has_a_list() -> None:
    assert set(SUPPORTED) <= set(HALLUCINATION_PHRASES)


@pytest.mark.parametrize("text", ENGLISH_ARTEFACTS)
def test_english_artefacts_are_dropped_only_for_english(text: str) -> None:
    assert is_hallucination(_segment(text), "en") is True
    assert is_hallucination(_segment(text), "tr") is False


def test_english_fold_keeps_the_dotted_i() -> None:
    assert phrase_key("SUBTITLES BY THE AMARA.ORG COMMUNITY", "en") == (
        "subtitles by the amaraorg community"
    )
    assert phrase_key("SUBTITLES", "tr") == "subtıtles"  # the Turkish fold, unchanged


@pytest.mark.parametrize(
    "text",
    [
        "Thank you. My number is on the form.",
        "Thanks for watching the account for me.",
        "Please subscribe me to the newsletter.",
        "Thank you so much",
    ],
)
def test_english_phrases_match_only_whole_segments(text: str) -> None:
    assert is_hallucination(_segment(text), "en") is False


def test_turkish_artefacts_are_kept_for_english() -> None:
    assert is_hallucination(_segment("Altyazı M.K."), "en") is False


@pytest.mark.parametrize("language", ["tr", "TR", "tr-TR"])
def test_source_text_picks_the_list_by_the_primary_subtag(language: str) -> None:
    transcript = _transcript(_segment("Merhaba."), _segment("Altyazı M.K."), _segment("Thank you."))

    source = source_text(transcript, language=language)

    assert source.text == "Merhaba. Thank you."
    assert source.dropped == 1


@pytest.mark.parametrize("language", ["xq", "xq-SECRETVALUE"])
def test_source_text_refuses_an_unsupported_language(language: str) -> None:
    with pytest.raises(UnsupportedLanguage) as excinfo:
        source_text(_transcript(_segment("Merhaba.")), language=language)

    assert "SECRETVALUE" not in str(excinfo.value)


def test_clean_module_is_pure() -> None:
    assert not (imported_roots(clean) & PURE_FORBIDDEN)
