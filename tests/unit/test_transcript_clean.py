"""Task 4.2: dropping Whisper's hallucinated lines and building the source text (pure)."""

import pytest

from tests.support import imported_roots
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
    assert HALLUCINATION_PHRASES == frozenset(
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

    source = source_text(transcript)

    assert source.text == "Merhaba. Görüşmek üzere."
    assert source.dropped == 2  # noqa: PLR2004
    assert source.segments == (
        SourceSegment(0.0, 1.0, 0, 8),
        SourceSegment(3.0, 4.5, 9, 24),
    )


@pytest.mark.parametrize(("nsp", "lp"), [(0.9, -1.5), (0.61, -1.01)])
def test_whisper_silence_rule_drops(nsp: float, lp: float) -> None:
    assert is_hallucination(_segment("Tamam.", nsp=nsp, lp=lp)) is True


@pytest.mark.parametrize(
    ("nsp", "lp"), [(0.9, -0.2), (0.1, -1.5), (0.6, -1.0), (None, None), (0.9, None), (None, -2.0)]
)
def test_whisper_silence_rule_keeps(nsp: float | None, lp: float | None) -> None:
    assert is_hallucination(_segment("Tamam.", nsp=nsp, lp=lp)) is False


def test_blank_segment_is_a_hallucination() -> None:
    assert is_hallucination(_segment("   ")) is True
    assert is_hallucination(_segment("")) is True


@pytest.mark.parametrize("text", ["Altyazı: M.K.", "ALTYAZI M.K", "altyazı mk"])
def test_phrase_key_variants(text: str) -> None:
    assert phrase_key(text) == "altyazı mk"


def test_phrase_key_collapses_spaces_and_punctuation() -> None:
    assert phrase_key("  İzlediğiniz   için,  teşekkürler! ") == "izlediğiniz için teşekkürler"


def test_no_segments_uses_text() -> None:
    transcript = Transcript(text="  Merhaba  ", segments=(), language="tr", duration_s=3.0)

    source = source_text(transcript)

    assert source.text == "Merhaba"
    assert source.segments == (SourceSegment(0.0, 3.0, 0, 7),)
    assert source.dropped == 0


def test_all_dropped_or_empty_gives_empty() -> None:
    only_noise = _transcript(_segment("Altyazı M.K."), _segment("Abone olmayı unutmayın."))
    empty = Transcript(text="", segments=(), language="tr", duration_s=3.0)

    for transcript in (only_noise, empty):
        source = source_text(transcript)
        assert source.text == ""
        assert source.segments == ()
    assert source_text(only_noise).dropped == 2  # noqa: PLR2004


def test_segments_are_stripped_and_joined_by_one_space() -> None:
    source = source_text(_transcript(_segment("  bir  "), _segment("iki\n")))

    assert source.text == "bir iki"
    assert [(s.char_start, s.char_end) for s in source.segments] == [(0, 3), (4, 7)]


def test_source_text_repr_hides_text() -> None:
    assert "SENTETIKMARKERQX" not in repr(source_text(_transcript(_segment("SENTETIKMARKERQX"))))


def test_clean_module_is_pure() -> None:
    assert not (imported_roots(clean) & PURE_FORBIDDEN)
