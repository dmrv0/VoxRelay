"""Drop Whisper's hallucinated lines and build the source text the masker works on (pure).

Whisper invents subtitle credits and sign-offs on silence. A segment is dropped when its phrase
key is on a short list of such artefacts nobody says on a call, or when Whisper's own silence rule
holds (`no_speech_prob` above 0.6 and `avg_logprob` below -1.0, both strict), or when it is blank.

The source text is the kept segments, each NFC-normalized and stripped, joined by one space. A
segment of zero-width characters only (U+200B to U+200D, U+FEFF) is blank. `pii_entities.raw_*`
offsets index it, and it can be rebuilt from the encrypted transcript with `source_text`.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Final

from voxrelay.pii.text import tr_casefold
from voxrelay.stt.model import Segment, Transcript

NO_SPEECH_PROB_MIN: Final = 0.6
AVG_LOGPROB_MAX: Final = -1.0
HALLUCINATION_PHRASES: Final[frozenset[str]] = frozenset(
    {
        "altyazı mk",
        "izlediğiniz için teşekkürler",
        "izlediğiniz için teşekkür ederim",
        "abone olmayı unutmayın",
        "beğenmeyi ve abone olmayı unutmayın",
    }
)
_WORD_RUN: Final = re.compile(r"\w+")
_ZERO_WIDTH: Final = re.compile("[\u200b-\u200d\ufeff]")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text).strip()


def _blank(text: str) -> bool:
    return not _ZERO_WIDTH.sub("", text).strip()


def phrase_key(text: str) -> str:
    """Casefolded words of `text`, dots removed, single-spaced: `Altyazı M.K.` is `altyazı mk`."""
    return " ".join(_WORD_RUN.findall(tr_casefold(text).replace(".", "")))


def is_hallucination(segment: Segment) -> bool:
    """True for a blank segment, a known artefact phrase or Whisper's own silence rule."""
    if _blank(segment.text) or phrase_key(segment.text) in HALLUCINATION_PHRASES:
        return True
    probability, logprob = segment.no_speech_prob, segment.avg_logprob
    return (
        probability is not None
        and logprob is not None
        and probability > NO_SPEECH_PROB_MIN
        and logprob < AVG_LOGPROB_MAX
    )


@dataclass(frozen=True)
class SourceSegment:
    """A kept segment: its timing and its `[char_start, char_end)` range in the source text."""

    start_s: float
    end_s: float
    char_start: int
    char_end: int


@dataclass(frozen=True)
class SourceText:
    text: str = field(repr=False)
    segments: tuple[SourceSegment, ...]
    dropped: int


def source_text(transcript: Transcript) -> SourceText:
    """The cleaned text of `transcript`; without segments its stripped `text` is one segment."""
    if transcript.segments:
        kept = [seg for seg in transcript.segments if not is_hallucination(seg)]
        dropped = len(transcript.segments) - len(kept)
        pieces = [(seg.start_s, seg.end_s, _nfc(seg.text)) for seg in kept]
    else:
        dropped = 0
        pieces = (
            [] if _blank(transcript.text) else [(0.0, transcript.duration_s, _nfc(transcript.text))]
        )
    segments: list[SourceSegment] = []
    position = 0
    for start_s, end_s, text in pieces:
        segments.append(SourceSegment(start_s, end_s, position, position + len(text)))
        position += len(text) + 1
    return SourceText(" ".join(text for _, _, text in pieces), tuple(segments), dropped)
