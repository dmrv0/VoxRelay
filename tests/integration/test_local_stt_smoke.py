"""Task 3.2: opt-in smoke test of the real faster-whisper model (downloads a model; never default).

Run in an image built with `LOCAL_STT=1`:
`docker compose run --rm tests pytest -m local_stt tests/integration/test_local_stt_smoke.py`.
"""

from uuid import UUID

import pytest

from tests.fakes.wav import wav_bytes
from voxrelay.stt.local import LocalSTT
from voxrelay.stt.model import SttRequest

pytest.importorskip("faster_whisper")

pytestmark = pytest.mark.local_stt
SECONDS = 2.0


def test_local_whisper_tiny_transcribes_silence() -> None:
    request = SttRequest(UUID(int=1), wav_bytes(seconds=SECONDS), SECONDS, "tr")

    transcript = LocalSTT("tiny").transcribe(request)

    assert transcript.duration_s == SECONDS
    assert transcript.language == "tr"
    assert LocalSTT("tiny").provider == "local"
