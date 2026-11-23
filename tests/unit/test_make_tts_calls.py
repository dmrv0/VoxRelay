"""`scripts/make_tts_calls.py`: fictional English calls, one speaker per channel, plus a manifest.

The speech tools (`say`, `afconvert`) are replaced by a fake runner that writes a short tone, so
the test runs anywhere and never needs macOS.
"""

import io
import json
import shutil
import struct
import wave
from collections.abc import Sequence
from pathlib import Path

import pytest

from scripts import make_tts_calls as tts
from voxrelay.stt.audio import inspect_wav

_TURN_FRAMES = 400


def _mono(frames: int, value: int = 1000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(tts.SAMPLE_WIDTH)
        handle.setframerate(tts.SAMPLE_RATE)
        handle.writeframes(struct.pack(f"<{frames}h", *([value] * frames)))
    return buffer.getvalue()


class FakeRunner:
    """Records each command; `afconvert` writes a short mono WAV where it was asked to."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def __call__(self, command: Sequence[str]) -> None:
        self.commands.append(list(command))
        if command[0] == "afconvert":
            Path(command[-1]).write_bytes(_mono(_TURN_FRAMES))


def _frames(data: bytes) -> tuple[int, list[tuple[int, int]]]:
    with wave.open(io.BytesIO(data), "rb") as handle:
        channels = handle.getnchannels()
        raw = handle.readframes(handle.getnframes())
    count = len(raw) // 4
    values = struct.unpack(f"<{count * 2}h", raw)
    return channels, list(zip(values[0::2], values[1::2], strict=True))


def test_every_call_is_english_fictional_and_has_both_speakers() -> None:
    assert len(tts.CALLS) >= 3  # noqa: PLR2004
    for call in tts.CALLS:
        assert {turn.speaker for turn in call.turns} == {tts.CALLER, tts.AGENT}
        assert call.recorded_at.endswith("+03:00")


def test_stereo_puts_each_turn_on_its_speakers_channel_in_order() -> None:
    caller = _mono(10, 111)
    agent = _mono(20, 222)

    channels, frames = _frames(tts.stereo([(tts.CALLER, caller), (tts.AGENT, agent)], gap_frames=5))

    assert channels == 2  # noqa: PLR2004
    assert frames[:10] == [(111, 0)] * 10
    assert frames[10:15] == [(0, 0)] * 5
    assert frames[15:35] == [(0, 222)] * 20
    assert frames[35:] == [(0, 0)] * 5


def test_stereo_refuses_audio_in_another_format() -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(tts.SAMPLE_WIDTH)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00")

    with pytest.raises(ValueError, match="8 kHz mono 16-bit"):
        tts.stereo([(tts.CALLER, buffer.getvalue())], gap_frames=1)


def test_write_calls_makes_valid_wavs_and_a_manifest(tmp_path: Path) -> None:
    runner = FakeRunner()
    out = tmp_path / "local" / "tts-calls"

    tts.write_calls(out, runner)

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == tts.manifest()
    for entry in manifest["recordings"]:
        assert entry["language"] == "en"
        info = inspect_wav((out / entry["file"]).read_bytes())
        assert info.duration_s > 0
    voices = {command[2] for command in runner.commands if command[0] == "say"}
    assert voices == {tts.VOICES[tts.CALLER], tts.VOICES[tts.AGENT]}
    assert not list(out.glob("**/*.aiff"))  # the intermediate files are gone


def test_say_and_afconvert_get_8_khz_16_bit_mono(tmp_path: Path) -> None:
    runner = FakeRunner()

    tts.synthesize("Hello there.", "Daniel", tmp_path, runner)

    say, convert = runner.commands
    assert say[:3] == ["say", "-v", "Daniel"]
    assert "Hello there." in say
    assert convert[:5] == ["afconvert", "-f", "WAVE", "-d", "LEI16@8000"]
    assert "-c" in convert
    assert convert[convert.index("-c") + 1] == "1"


def test_output_outside_local_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="local/"):
        tts.check_out(tmp_path / "elsewhere", repo_root=tmp_path)


def test_output_inside_local_is_accepted(tmp_path: Path) -> None:
    assert tts.check_out(tmp_path / "local" / "x", repo_root=tmp_path) == tmp_path / "local" / "x"


def test_missing_tools_stop_with_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    with pytest.raises(SystemExit, match="macOS"):
        tts.check_tools()


def test_tools_present_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    tts.check_tools()


def test_main_writes_into_the_given_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[Path] = []
    monkeypatch.setattr(tts, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(tts, "check_tools", lambda: None)
    monkeypatch.setattr(tts, "write_calls", lambda out, _runner: written.append(out))

    tts.main(["--out", str(tmp_path / "local" / "calls")])

    assert written == [tmp_path / "local" / "calls"]


def test_run_raises_when_a_tool_fails() -> None:
    with pytest.raises(SystemExit, match="false"):
        tts.run(["false"])


def test_run_passes_when_a_tool_succeeds() -> None:
    tts.run(["true"])
