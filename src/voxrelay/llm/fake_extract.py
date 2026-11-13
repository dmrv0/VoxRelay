"""A scripted, thread-safe fake `IntentExtractor` for tests and the offline demo.

It reports no meeting and no complaint unless its script or `on_call` says so. The script is a
queue of extractions (returned) and exceptions (raised), one item per call, then the empty
default. Every call is recorded. It never touches the network.
"""

import threading
from collections import deque
from collections.abc import Callable, Iterable
from typing import Final
from uuid import UUID

from voxrelay.llm.extract_model import CallExtraction, ExtractRequest

FAKE_EXTRACT_PROVIDER: Final = "fake"
FAKE_EXTRACT_MODEL: Final = "fake-extract-1"


class FakeIntentExtractor:
    """Scripted `IntentExtractor`. `on_call` runs first; what it returns overrides the script."""

    def __init__(
        self,
        script: Iterable[CallExtraction | Exception] = (),
        *,
        on_call: Callable[[ExtractRequest], CallExtraction | None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._script: deque[CallExtraction | Exception] = deque(script)
        self._calls: list[ExtractRequest] = []
        self._on_call = on_call

    @property
    def provider(self) -> str:
        return FAKE_EXTRACT_PROVIDER

    @property
    def model(self) -> str:
        return FAKE_EXTRACT_MODEL

    @property
    def calls(self) -> list[ExtractRequest]:
        """A copy of every request so far, oldest first."""
        with self._lock:
            return list(self._calls)

    def call_count(self, recording_id: UUID | None = None) -> int:
        """How many requests were made, for one recording or (default) for all."""
        with self._lock:
            if recording_id is None:
                return len(self._calls)
            return sum(1 for call in self._calls if call.recording_id == recording_id)

    def extract(self, request: ExtractRequest) -> CallExtraction:
        """Record the call; return the hook's answer, else raise or return the next script item."""
        with self._lock:
            self._calls.append(request)
        hooked = self._on_call(request) if self._on_call is not None else None
        if hooked is not None:
            return hooked
        with self._lock:
            item = self._script.popleft() if self._script else CallExtraction.empty()
        if isinstance(item, Exception):
            raise item
        return item
