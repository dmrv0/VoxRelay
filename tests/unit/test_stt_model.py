"""Task 3.1: the normalized transcript model and its canonical raw bytes (voxrelay.stt.model)."""

import json
from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError

from voxrelay.stt.model import (
    Segment,
    SttRequest,
    Transcript,
    transcript_from_bytes,
    transcript_to_bytes,
)

MARKER = "SENTETIKMARKERQX"
AUDIO = b"AUDIOSENTINEL" + bytes(range(32))


def _transcript() -> Transcript:
    segment = Segment(
        start_s=0.0, end_s=1.5, text=f"{MARKER} ışğ", no_speech_prob=0.1, avg_logprob=-0.3
    )
    return Transcript(text=f"{MARKER} ışğ", segments=(segment,), language="tr", duration_s=3.0)


def test_transcript_bytes_round_trip_and_canonical() -> None:
    transcript = _transcript()

    data = transcript_to_bytes(transcript)

    assert data == transcript_to_bytes(transcript)
    assert transcript_from_bytes(data) == transcript
    parsed = json.loads(data)
    assert parsed["v"] == 1
    assert set(parsed) == {"v", "text", "segments", "language", "duration_s"}
    assert "ışğ".encode() in data
    assert b"\\u" not in data
    canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert data == canonical.encode("utf-8")


def test_empty_transcript_round_trips() -> None:
    empty = Transcript(text="", language="tr", duration_s=2.0)

    assert transcript_from_bytes(transcript_to_bytes(empty)) == empty
    assert empty.segments == ()


def test_reprs_hide_text_and_audio() -> None:
    transcript = _transcript()
    request = SttRequest(UUID(int=1), AUDIO, 1.0, "tr")

    for text in (repr(transcript), repr(transcript.segments[0]), repr(request)):
        assert MARKER not in text
        assert "AUDIOSENTINEL" not in text
        assert repr(AUDIO) not in text


def _payload(**changes: Any) -> bytes:
    base: dict[str, Any] = {
        "v": 1,
        "text": "x",
        "segments": [],
        "language": "tr",
        "duration_s": 1.0,
    }
    merged = {**base, **changes}
    return json.dumps({key: value for key, value in merged.items() if value is not None}).encode()


@pytest.mark.parametrize(
    "data",
    [
        pytest.param(b"{", id="truncated-json"),
        pytest.param(b"\xff\xfe", id="not-utf8"),
        pytest.param(b"[]", id="not-an-object"),
        pytest.param(_payload(v=2, extra=MARKER), id="future-version"),
        pytest.param(_payload(text=None, extra=MARKER), id="missing-text"),
        pytest.param(_payload(extra=MARKER), id="extra-key"),
        pytest.param(_payload(duration_s=-1.0, extra=MARKER), id="negative-duration"),
    ],
)
def test_transcript_from_bytes_rejects_garbage(data: bytes) -> None:
    with pytest.raises(ValueError) as excinfo:
        transcript_from_bytes(data)

    assert str(excinfo.value) == "invalid raw transcript"
    assert MARKER not in repr(excinfo.value)
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__


@pytest.mark.parametrize(
    "fields",
    [
        {"start_s": 2.0, "end_s": 1.0},
        {"start_s": -1.0, "end_s": 1.0},
        {"start_s": float("nan"), "end_s": 1.0},
        {"start_s": 0.0, "end_s": float("inf")},
    ],
)
def test_segment_validation(fields: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        Segment(text="x", **fields)


def test_models_are_frozen_and_forbid_extra_keys() -> None:
    segment = Segment(start_s=0.0, end_s=1.0, text="x")

    with pytest.raises(ValidationError):
        segment.text = "y"
    with pytest.raises(ValidationError):
        Transcript.model_validate({"text": "x", "language": "tr", "duration_s": 1.0, "more": 1})
