"""A scripted, thread-safe fake `NameDetector` for tests and the offline demo.

It finds no names unless its script or `on_call` says so: the script is a queue of name tuples
(returned) and exceptions (raised), one item per call, then the empty default. Every call is
recorded. It never touches the network. With it, names are found by patterns only, and the masked
text that results is permanent: see the README.
"""

import threading
from collections import deque
from collections.abc import Callable, Iterable
from typing import Final
from uuid import UUID

from voxrelay.llm.model import NameRequest

FAKE_NAMES_PROVIDER: Final = "fake"
FAKE_NAMES_MODEL: Final = "fake-names-1"


class FakeNameDetector:
    """Scripted `NameDetector`. `on_call` runs first; names it returns override the script."""

    def __init__(
        self,
        script: Iterable[tuple[str, ...] | Exception] = (),
        *,
        on_call: Callable[[NameRequest], tuple[str, ...] | None] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._script: deque[tuple[str, ...] | Exception] = deque(script)
        self._calls: list[NameRequest] = []
        self._on_call = on_call

    @property
    def provider(self) -> str:
        return FAKE_NAMES_PROVIDER

    @property
    def model(self) -> str:
        return FAKE_NAMES_MODEL

    @property
    def calls(self) -> list[NameRequest]:
        """A copy of every request so far, oldest first."""
        with self._lock:
            return list(self._calls)

    def call_count(self, recording_id: UUID | None = None) -> int:
        """How many requests were made, for one recording or (default) for all."""
        with self._lock:
            if recording_id is None:
                return len(self._calls)
            return sum(1 for call in self._calls if call.recording_id == recording_id)

    def detect_names(self, request: NameRequest) -> tuple[str, ...]:
        """Record the call; return the hook's names, else raise or return the next scripted item."""
        with self._lock:
            self._calls.append(request)
        hooked = self._on_call(request) if self._on_call is not None else None
        if hooked is not None:
            return hooked
        with self._lock:
            item = self._script.popleft() if self._script else ()
        if isinstance(item, Exception):
            raise item
        return item
