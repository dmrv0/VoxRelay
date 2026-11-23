"""Make fictional English test calls with macOS speech synthesis, plus their manifest.

    python scripts/make_tts_calls.py [--out local/tts-calls]

Every word is made up here, in this file: invented names, test numbers (the Visa test card, the
NANP `555-01xx` range, Ofcom's drama range `07700 900xxx`, HMRC's example NI number), `example.com`
addresses. The caller speaks on the left channel (`Daniel`), the agent on the right (`Samantha`),
one turn after another; `say` renders each turn and `afconvert` turns it into 8 kHz mono 16-bit
PCM, and the turns are laid out on a stereo track like the samples (`scripts/make_samples.py`).
The output must stay under `local/` (git ignored): it is test audio, never committed.

macOS only (`say`, `afconvert`). Tenant `demo`, calls in the week before the CRM mock's booking
window (2027-03-08 onwards), `language` `en`.
"""

import argparse
import io
import json
import shutil
import struct
import subprocess
import tempfile
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
SAMPLE_RATE: Final = 8000
SAMPLE_WIDTH: Final = 2  # bytes: 16-bit
GAP_FRAMES: Final = SAMPLE_RATE // 2  # half a second between turns
CALLER: Final = "caller"
AGENT: Final = "agent"
VOICES: Final = {CALLER: "Daniel", AGENT: "Samantha"}
_LEFT: Final = CALLER
TENANT: Final = {"id": "demo", "name": "VoxRelay Demo"}
TOOLS: Final = ("say", "afconvert")

Runner = Callable[[Sequence[str]], None]


@dataclass(frozen=True)
class Turn:
    speaker: str
    text: str


@dataclass(frozen=True)
class Call:
    ident: str
    recorded_at: str
    turns: tuple[Turn, ...]


def _turns(*pairs: tuple[str, str]) -> tuple[Turn, ...]:
    return tuple(Turn(speaker, text) for speaker, text in pairs)


CALLS: Final = (
    Call(
        "en_call_001",
        "2027-03-01T10:15:00+03:00",
        _turns(
            (AGENT, "Good morning, thanks for calling. How can I help?"),
            (CALLER, "Hi, my name is Oliver Brandt. I'd like to book a service visit."),
            (AGENT, "Of course. Can I take a phone number?"),
            (CALLER, "Sure, it's two one two, five five five, oh one four seven."),
            (AGENT, "Thank you. And an email address?"),
            (CALLER, "oliver dot brandt at example dot com."),
            (AGENT, "Would next Tuesday at four pm work?"),
            (CALLER, "Tuesday at four is perfect."),
        ),
    ),
    Call(
        "en_call_002",
        "2027-03-01T14:40:00+03:00",
        _turns(
            (AGENT, "Hello, this is Megan speaking. What can I do for you?"),
            (CALLER, "I was charged twice for my last order and nobody answered my emails."),
            (AGENT, "I'm sorry about that. Could you read me the card number?"),
            (CALLER, "Four one one one, one one one one, one one one one, one one one one."),
            (AGENT, "Is your mobile still oh seven seven double oh, nine double oh one two three?"),
            (CALLER, "Yes, that's right."),
            (AGENT, "I'll refund the second charge today."),
        ),
    ),
    Call(
        "en_call_003",
        "2027-03-02T09:05:00+03:00",
        _turns(
            (AGENT, "Good morning, you're through to bookings."),
            (CALLER, "Hello, this is Priya Nandakumar. I need to move my appointment."),
            (AGENT, "No problem. For security, what's your National Insurance number?"),
            (CALLER, "Q Q one two three four five six C."),
            (AGENT, "And your postcode?"),
            (CALLER, "S W one A, one A A. I live at 42 Larchmont Road."),
            (AGENT, "I can offer Thursday morning or Friday at half past two."),
            (CALLER, "Friday at half past two, please."),
        ),
    ),
    Call(
        "en_call_004",
        "2027-03-03T11:20:00+03:00",
        _turns(
            (AGENT, "Thanks for calling, may I have your name?"),
            (CALLER, "It's Will Hartley, that's H A R T L E Y."),
            (AGENT, "Thank you, Mr Hartley. I will check the account."),
            (CALLER, "My social security number is one two three, four five, six seven eight nine"),
            (AGENT, "Got it. A technician can come the day after tomorrow in the afternoon."),
            (CALLER, "That works. The heating has been broken for a week, it is very frustrating."),
        ),
    ),
)


def run(command: Sequence[str]) -> None:
    """Run one tool; stop with its name if it fails (its output is shown as it is)."""
    if subprocess.run(list(command), check=False).returncode != 0:  # noqa: S603 - fixed tools
        raise SystemExit(f"{command[0]} failed")


def synthesize(text: str, voice: str, work: Path, runner: Runner) -> bytes:
    """`text` spoken by `voice`, as an 8 kHz mono 16-bit WAV."""
    aiff, wav = work / "turn.aiff", work / "turn.wav"
    runner(["say", "-v", voice, "-o", str(aiff), text])
    runner(["afconvert", "-f", "WAVE", "-d", "LEI16@8000", "-c", "1", str(aiff), str(wav)])
    data = wav.read_bytes()
    aiff.unlink(missing_ok=True)
    wav.unlink()
    return data


def _mono_frames(data: bytes) -> tuple[int, ...]:
    with wave.open(io.BytesIO(data), "rb") as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (
            1,
            SAMPLE_WIDTH,
            SAMPLE_RATE,
        ):
            raise ValueError("expected 8 kHz mono 16-bit audio")
        raw = handle.readframes(handle.getnframes())
    return struct.unpack(f"<{len(raw) // SAMPLE_WIDTH}h", raw)


def stereo(turns: Sequence[tuple[str, bytes]], gap_frames: int = GAP_FRAMES) -> bytes:
    """The turns one after another, each on its speaker's channel, `gap_frames` of silence after."""
    frames: list[tuple[int, int]] = []
    for speaker, data in turns:
        for value in _mono_frames(data):
            frames.append((value, 0) if speaker == _LEFT else (0, value))
        frames.extend([(0, 0)] * gap_frames)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(b"".join(struct.pack("<hh", left, right) for left, right in frames))
    return buffer.getvalue()


def manifest() -> dict[str, Any]:
    """`manifest.json` for the calls: `file` is relative to the manifest's own directory."""
    return {
        "tenants": [TENANT],
        "recordings": [
            {
                "id": call.ident,
                "tenant_id": TENANT["id"],
                "file": f"recordings/{call.ident}.wav",
                "language": "en",
                "channel": "phone",
                "recorded_at": call.recorded_at,
            }
            for call in CALLS
        ],
    }


def write_calls(out: Path, runner: Runner) -> None:
    (out / "recordings").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        for call in CALLS:
            turns = [
                (turn.speaker, synthesize(turn.text, VOICES[turn.speaker], Path(work), runner))
                for turn in call.turns
            ]
            (out / "recordings" / f"{call.ident}.wav").write_bytes(stereo(turns))
    (out / "manifest.json").write_text(json.dumps(manifest(), indent=2) + "\n", encoding="utf-8")


def check_out(out: Path, repo_root: Path) -> Path:
    """`out`, if it lies under `<repo>/local/` (git ignored); stop otherwise."""
    resolved = out.resolve()
    if not resolved.is_relative_to((repo_root / "local").resolve()):
        raise SystemExit("the output must be under local/ (git ignored)")
    return out


def check_tools() -> None:
    missing = [tool for tool in TOOLS if shutil.which(tool) is None]
    if missing:
        raise SystemExit(f"needs macOS speech tools: {', '.join(missing)} not found")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Make fictional English test calls.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "local" / "tts-calls")
    out = check_out(parser.parse_args(argv).out, REPO_ROOT)
    check_tools()
    write_calls(out, run)


if __name__ == "__main__":
    main()
