"""Regenerate the synthetic sample recordings and `samples/manifest.json` (deterministic).

    python scripts/make_samples.py [--out samples]

The audio is made up: two tones on two channels (one "speaker" per channel) with gaps, 8 kHz
stereo 16-bit PCM, a few seconds each. It carries no speech; with `STT_PROVIDER=fake` the
pipeline returns a fixed fictional Turkish sentence for every file. What the set shows:

- `call_001`..`call_004`, `call_006`: ordinary recordings;
- `call_005`: truncated on purpose, the header declares more audio than the file holds, so the
  pipeline fails it once, visibly, as `audio_truncated`;
- `call_007`: byte-identical to `call_001`, yet its own call (every recording is processed on its
  own, nothing is deduplicated by audio content).

The calls are spread over Monday 2027-03-01 to Wednesday 2027-03-03 (business hours, +03:00),
the week before the CRM mock's booking window (2027-03-08 onwards).
"""

import argparse
import io
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any, Final

SAMPLE_RATE: Final = 8000
CHANNELS: Final = 2
SAMPLE_WIDTH: Final = 2  # bytes: 16-bit
AMPLITUDE: Final = 6000
TRUNCATED_BYTES: Final = 2048
BURST_ON_S: Final = 0.4
BURST_PERIOD_S: Final = 0.7
TENANT: Final = {"id": "demo", "name": "VoxRelay Demo"}


class Sample:
    """One recording of the set: id, local start (date and time), length and kind."""

    def __init__(self, ident: str, at: str, seconds: float, *, truncated: bool = False) -> None:
        self.ident = ident
        self.recorded_at = f"{at}+03:00"
        self.seconds = seconds
        self.truncated = truncated


SAMPLES: Final = (
    Sample("call_001", "2027-03-01T09:12:10", 3.0),
    Sample("call_002", "2027-03-01T09:40:35", 2.5),
    Sample("call_003", "2027-03-02T10:05:02", 2.0),
    Sample("call_004", "2027-03-02T10:31:48", 3.0),
    Sample("call_005", "2027-03-02T11:02:20", 4.0, truncated=True),
    Sample("call_006", "2027-03-03T11:30:55", 2.5),
    Sample("call_007", "2027-03-03T12:04:50", 3.0),  # same audio as call_001
)
DUPLICATE_OF: Final = {"call_007": "call_001"}


def _channel(freq: float, seconds: float, offset_s: float) -> list[int]:
    """A tone that is on for 0.4 s, off for 0.3 s, starting `offset_s` into the file."""
    samples: list[int] = []
    for n in range(int(seconds * SAMPLE_RATE)):
        t = n / SAMPLE_RATE - offset_s
        on = t >= 0 and (t % BURST_PERIOD_S) < BURST_ON_S
        samples.append(int(AMPLITUDE * math.sin(2 * math.pi * freq * t)) if on else 0)
    return samples


def wav_bytes(seconds: float) -> bytes:
    """A valid stereo WAV: the caller on the left channel, the agent on the right."""
    left = _channel(440.0, seconds, 0.0)
    right = _channel(330.0, seconds, 0.35)
    frames = b"".join(struct.pack("<hh", a, b) for a, b in zip(left, right, strict=True))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(frames)
    return buffer.getvalue()


def audio_for(sample: Sample) -> bytes:
    """The file's bytes: a truncated sample keeps its full header and only the first 2 KB."""
    source = SAMPLES[0] if sample.ident in DUPLICATE_OF else sample
    data = wav_bytes(source.seconds)
    return data[:TRUNCATED_BYTES] if sample.truncated else data


def manifest() -> dict[str, Any]:
    """`samples/manifest.json`: `file` is relative to the manifest's own directory."""
    return {
        "tenants": [TENANT],
        "recordings": [
            {
                "id": s.ident,
                "tenant_id": TENANT["id"],
                "file": f"recordings/{s.ident}.wav",
                "language": "tr",
                "channel": "phone",
                "recorded_at": s.recorded_at,
            }
            for s in SAMPLES
        ],
    }


def write_samples(out: Path) -> None:
    (out / "recordings").mkdir(parents=True, exist_ok=True)
    for sample in SAMPLES:
        (out / "recordings" / f"{sample.ident}.wav").write_bytes(audio_for(sample))
    (out / "manifest.json").write_text(json.dumps(manifest(), indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate the synthetic sample recordings.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "samples")
    write_samples(parser.parse_args().out)


if __name__ == "__main__":
    main()
