"""Types shared by the PII detectors: kinds, detectors, spans, name patterns, placeholders."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class PiiType(StrEnum):
    """Values stored in `pii_entities.type`."""

    NAME = "NAME"
    PHONE = "PHONE"
    EMAIL = "EMAIL"
    TCKN = "TCKN"
    CARD = "CARD"
    IBAN = "IBAN"
    NUMBER = "NUMBER"
    PLATE = "PLATE"
    DOB = "DOB"
    ADDRESS = "ADDRESS"
    SSN = "SSN"  # US Social Security number
    NINO = "NINO"  # UK National Insurance number
    POSTCODE = "POSTCODE"  # UK postcode


class Detector(StrEnum):
    """Values stored in `pii_entities.detector`."""

    TCKN_CHECKSUM = "tckn_checksum"
    LUHN = "luhn"
    IBAN_MOD97 = "iban_mod97"
    REGEX = "regex"
    CONTEXT = "context"
    LLM = "llm"
    PATTERN = "pattern"


@dataclass(frozen=True, order=True)
class Span:
    """A half-open character range `[start, end)` of the original text; carries no value."""

    start: int
    end: int
    type: PiiType
    detector: Detector

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError("invalid span")


@dataclass(frozen=True, order=True)
class Region:
    """A half-open character range `[start, end)` that is not PII (a protected booking time)."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end:
            raise ValueError("invalid region")


class Ranged(Protocol):
    """Anything with a half-open character range: a `Span` or a `Region`."""

    @property
    def start(self) -> int: ...

    @property
    def end(self) -> int: ...


@dataclass(frozen=True)
class WeakHit:
    """A weak pattern name (Turkish `ben X`): its text and where it stands in the searched text."""

    name: str
    start: int
    end: int


@dataclass(frozen=True)
class Patterns:
    """The names a language pack's patterns introduce in a text."""

    strong: tuple[str, ...]  # masked at every occurrence, first seen, deduplicated
    weak: tuple[WeakHit, ...]  # masked only where they stand


def overlaps(start: int, end: int, ranges: Sequence[Ranged]) -> bool:
    """True if `[start, end)` shares a character with any of `ranges`."""
    return any(item.start < end and start < item.end for item in ranges)


def placeholder(pii_type: PiiType) -> str:
    """The text that replaces a span of this kind, e.g. `[PHONE]`."""
    return f"[{pii_type.value}]"


def _by_position(item: Ranged) -> tuple[int, int]:
    return item.start, item.end


def cut_around(start: int, end: int, blockers: Sequence[Ranged]) -> list[tuple[int, int]]:
    """`[start, end)` without the ranges of `blockers`, as the parts that are left."""
    parts: list[tuple[int, int]] = []
    cursor = start
    for span in sorted(blockers, key=_by_position):
        if span.end <= cursor or span.start >= end:
            continue
        if span.start > cursor:
            parts.append((cursor, span.start))
        cursor = max(cursor, span.end)
    if cursor < end:
        parts.append((cursor, end))
    return parts


def drop_covered(
    positions: Sequence[int], spans: Sequence[Ranged], *, keep_start: bool
) -> list[int]:
    """`positions` (sorted) that no span covers.

    With `keep_start` a position equal to a span's start stays (a token that begins a span still
    counts as one token); otherwise it is dropped like every other covered position.
    """
    ordered = sorted(spans, key=_by_position)
    kept: list[int] = []
    index = 0
    for position in positions:
        while index < len(ordered) and ordered[index].end <= position:
            index += 1
        if index == len(ordered) or position < ordered[index].start:
            kept.append(position)
        elif keep_start and position == ordered[index].start:
            kept.append(position)
    return kept
