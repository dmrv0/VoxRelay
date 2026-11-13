"""Test probes: capture `demo.*` log records and scan them for leaked values."""

import logging
from collections.abc import Iterable


class LogProbe(logging.Handler):
    """Collects every record emitted under the `voxrelay` logger tree (any level)."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def events(self) -> list[str]:
        return [str(record.msg) for record in self.records]

    def by_event(self, event: str) -> list[logging.LogRecord]:
        return [record for record in self.records if str(record.msg) == event]

    def dump(self) -> str:
        """Everything a record carries (message, args, extras, exception), as one string."""
        return "\n".join(repr(record.__dict__) for record in self.records)


def leaked(haystack: str, needles: Iterable[str]) -> list[str]:
    """Return the needles (non-empty) that occur in `haystack`."""
    return [needle for needle in needles if needle and needle in haystack]
