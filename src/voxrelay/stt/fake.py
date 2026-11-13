"""A scripted, thread-safe fake speech-to-text provider for tests and the offline demo.

`FakeSTT` returns a fixed fictional Turkish sentence for every request unless its script says
otherwise: the script is a queue of `Transcript`s (returned) and `Exception`s (raised), one item
per call, then the default again. Every call is recorded (`calls`, `call_count`) so a test can
prove that a recording was, or was not, sent to a provider. It never touches the network and its
text is made up: no real names, numbers or call content.
"""

import dataclasses
import threading
from collections import deque
from collections.abc import Callable, Iterable
from typing import Final
from uuid import UUID

from voxrelay.stt.model import Segment, SttRequest, Transcript

FAKE_PROVIDER: Final = "fake"
FAKE_MODEL: Final = "fake-stt-1"
# Fictional on purpose: no real person, number, address or call content.
SYNTHETIC_TEXT: Final = (
    "Merhaba, bu sentetik bir deneme kaydıdır. Yarın öğleden sonra bir görüşme ayarlamak istiyorum."
)


class FakeSTT:
    """Scripted `SpeechToText`. `on_call` runs on every call, before the script's next item.

    `calls` keeps every request. With `keep_audio=False` (the worker's provider) the kept copy has
    empty `audio`: a long-running demo must not hold every recording's bytes in memory. `on_call`
    and the returned transcript are unaffected.
    """

    def __init__(
        self,
        script: Iterable[Transcript | Exception] = (),
        *,
        on_call: Callable[[SttRequest], None] | None = None,
        keep_audio: bool = True,
    ) -> None:
        self._keep_audio = keep_audio
        self._lock = threading.Lock()
        self._script: deque[Transcript | Exception] = deque(script)
        self._calls: list[SttRequest] = []
        self._on_call = on_call

    @property
    def provider(self) -> str:
        return FAKE_PROVIDER

    @property
    def model(self) -> str:
        return FAKE_MODEL

    def transcribe(self, request: SttRequest) -> Transcript:
        """Record the call, run the hook, then raise or return the next scripted item."""
        kept = request if self._keep_audio else dataclasses.replace(request, audio=b"")
        with self._lock:
            self._calls.append(kept)
        if self._on_call is not None:
            self._on_call(request)
        with self._lock:
            item = self._script.popleft() if self._script else None
        if isinstance(item, Exception):
            raise item
        return item if item is not None else _default(request)

    @property
    def calls(self) -> list[SttRequest]:
        """A copy of every request so far, oldest first."""
        with self._lock:
            return list(self._calls)

    def call_count(self, recording_id: UUID | None = None) -> int:
        """How many requests were made, for one recording or (default) for all."""
        with self._lock:
            if recording_id is None:
                return len(self._calls)
            return sum(1 for call in self._calls if call.recording_id == recording_id)


def _default(request: SttRequest) -> Transcript:
    segment = Segment(start_s=0.0, end_s=request.duration_s, text=SYNTHETIC_TEXT)
    return Transcript(
        text=SYNTHETIC_TEXT,
        segments=(segment,),
        language=request.language,
        duration_s=request.duration_s,
    )
