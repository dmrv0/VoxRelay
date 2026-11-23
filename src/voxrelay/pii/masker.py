"""Compose the detectors into one masking pipeline (pure, language-free).

Every rule that depends on a language comes from the `LanguagePack` the caller passes (see
`voxrelay.pii.lang`; Turkish is `voxrelay.pii.lang.tr`); this module never imports a pack. Order
(PLAN section 9): the pack's single deterministic pass (validated spans, then the context rule on
the digit stretches no validator claimed, then the other kinds), then names (patterns on the
pre-masked text, LLM names supplied by the caller), every occurrence of every name outside the
deterministic spans, then `apply_masks`. The text a name detector sees is `premask_for_llm`:
numbers and e-mails are already placeholders. Entities carry type, detector and offsets, never
values.

The deterministic detectors run to a fixed point: after the first pass they run again on the
masked text, anything new is mapped back to the source text and added, at most three times; a
fourth change means the text keeps shifting and the result is `MaskIncomplete`. So `mask_text` of
masked text changes nothing. `verify_masked` (the detectors once more, plus the pack's independent
residue checks) is a bug detector that never fires on output made here. `mask_with_packs` runs
several packs to one shared fixed point, for a text no single language owns (the summary).

Booking dates and times are recognised first (the pack's protected spans) and every fuzzy rule is
forbidden from masking inside them (Turkish: the read-back join, context numbers, no-TLD e-mails,
addresses, the birthday cue, bare plates and the weak `ben X` names). Validated numbers, literal `@`
addresses, a birth date after `doğum tarih...`/`doğdum` and LLM names are not fuzzy and always win.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final
from zoneinfo import ZoneInfo

from voxrelay.pii.lang import LanguagePack
from voxrelay.pii.model import Detector, PiiType, Span, WeakHit, overlaps, placeholder
from voxrelay.stt.clean import SourceText

# Bump when detection changes in a way stored rows should pick up: the mask step masks a
# transcript again when its stored version differs (NULL, from before versioning, always does).
MASKER_VERSION: Final = 6  # 6: language packs (the English pack, SSN, NINO, POSTCODE)
MAX_CHUNK_CHARS: Final = 6000
CHUNK_OVERLAP_CHARS: Final = 200
MAX_ROUNDS: Final = 3
_ISTANBUL: Final = ZoneInfo("Europe/Istanbul")
_OVERLAPPING: Final = "overlapping spans"


def reference_year(recorded_at: datetime) -> int:
    """The calendar year of a call in Europe/Istanbul (what dates in it are measured against)."""
    if recorded_at.tzinfo is None:
        raise ValueError("recorded_at needs a timezone")
    return recorded_at.astimezone(_ISTANBUL).year


def single_pass_spans(
    text: str, year: int | None = None, *, pack: LanguagePack
) -> tuple[Span, ...]:
    """The pack's one deterministic pass over `text`: e-mails, numbers and the other kinds, sorted.

    `deterministic_spans` repeats it on the masked text. `year` is the year of the call (see
    `reference_year`); None means "no idea".
    """
    return pack.single_pass_spans(text, year)


def _raw_position(position: int, entities: Sequence["Entity"], *, end: bool) -> int:
    """The source position of a masked one; inside a placeholder it is that entity's edge."""
    for entity in entities:
        if entity.masked_end > position and entity.masked_start < position:
            return entity.raw_end if end else entity.raw_start
        if entity.masked_end > position:
            break
    return _to_raw(position, entities)


def _joined(spans: Sequence[Span]) -> tuple[Span, ...]:
    """Overlapping spans become one over their union; an e-mail, then the first, names the kind."""
    joined: list[Span] = []
    for span in sorted(spans):
        if joined and span.start < joined[-1].end:
            last = joined.pop()
            keep = span if span.type is PiiType.EMAIL else last
            joined.append(Span(last.start, max(last.end, span.end), keep.type, keep.detector))
        else:
            joined.append(span)
    return tuple(joined)


def deterministic_spans(
    text: str, year: int | None = None, *, pack: LanguagePack
) -> tuple[Span, ...]:
    """`single_pass_spans` run to a fixed point on the masked text (see the module docstring).

    Raises `MaskIncomplete` if a fourth round still finds something.
    """
    spans = single_pass_spans(text, year, pack=pack)
    if not spans:  # the masked text would be the text itself
        return spans
    for _ in range(MAX_ROUNDS):
        masked = apply_masks(text, spans)
        found = single_pass_spans(masked.text, year, pack=pack)
        if not found:
            return spans
        grown = _joined(
            [
                *spans,
                *(
                    Span(
                        _raw_position(span.start, masked.entities, end=False),
                        _raw_position(span.end, masked.entities, end=True),
                        span.type,
                        span.detector,
                    )
                    for span in found
                ),
            ]
        )
        if grown == spans:
            return spans
        spans = grown
    if single_pass_spans(apply_masks(text, spans).text, year, pack=pack):
        raise MaskIncomplete
    return spans


@dataclass(frozen=True)
class Entity:
    """One masked range: raw offsets in the source text, masked offsets in the result."""

    type: PiiType
    detector: Detector
    raw_start: int
    raw_end: int
    masked_start: int
    masked_end: int


@dataclass(frozen=True)
class Masked:
    text: str = field(repr=False)
    entities: tuple[Entity, ...]


def apply_masks(text: str, spans: Sequence[Span]) -> Masked:
    """Replace each span by its placeholder; `ValueError` if spans overlap or leave the text."""
    parts: list[str] = []
    entities: list[Entity] = []
    raw_position = 0
    masked_position = 0
    for span in sorted(spans):
        if span.start < raw_position or span.end > len(text):
            raise ValueError(_OVERLAPPING)
        parts.append(text[raw_position : span.start])
        masked_position += span.start - raw_position
        label = placeholder(span.type)
        parts.append(label)
        entities.append(
            Entity(
                span.type,
                span.detector,
                span.start,
                span.end,
                masked_position,
                masked_position + len(label),
            )
        )
        masked_position += len(label)
        raw_position = span.end
    parts.append(text[raw_position:])
    return Masked("".join(parts), tuple(entities))


def premask_for_llm(text: str, year: int | None = None, *, pack: LanguagePack) -> str:
    """`text` with numbers and e-mails replaced: all a name detector is allowed to see."""
    return apply_masks(text, deterministic_spans(text, year, pack=pack)).text


def _to_raw(position: int, entities: Sequence[Entity]) -> int:
    """The raw position of a masked one that lies outside every entity."""
    shift = 0
    for entity in entities:
        if entity.masked_end > position:
            break
        shift = entity.raw_end - entity.masked_end
    return position + shift


def _weak_spans(
    hits: Iterable[WeakHit], entities: Sequence[Entity], known: frozenset[str], pack: LanguagePack
) -> list[Span]:
    """Weak names (`ben X`) nothing else named, as spans of the raw text (own occurrence only)."""
    return [
        Span(
            _to_raw(hit.start, entities), _to_raw(hit.end, entities), PiiType.NAME, Detector.PATTERN
        )
        for hit in hits
        if pack.fold(hit.name) not in known
    ]


def mask_text(
    text: str,
    llm_names: Iterable[str] = (),
    *,
    reference_year: int | None = None,
    pack: LanguagePack,
) -> Masked:
    """The whole pipeline on one string; `llm_names` are raw detector output (filtered here).

    `reference_year` is the year of the call: a date after `doğum günü` is a birth date only if
    its year is before it. None counts every explicit year (never the clock).
    """
    fixed = deterministic_spans(text, reference_year, pack=pack)
    premasked = apply_masks(text, fixed)
    patterns = pack.find_patterns(premasked.text)
    names = pack.usable_names(llm_names)
    strong = pack.name_spans(text, patterns.strong, Detector.PATTERN, exclude=fixed)
    known = frozenset(pack.fold(name) for name in (*patterns.strong, *names))
    booked = pack.protected_spans(text)
    weak = [
        span
        for span in _weak_spans(patterns.weak, premasked.entities, known, pack)
        if not overlaps(span.start, span.end, booked)
    ]
    llm = pack.name_spans(text, names, Detector.LLM, exclude=[*fixed, *strong, *weak])
    return apply_masks(text, [*fixed, *strong, *weak, *llm])


@dataclass(frozen=True)
class MaskedSegment:
    start_s: float
    end_s: float
    text: str = field(repr=False)


@dataclass(frozen=True)
class MaskedTranscript:
    text: str = field(repr=False)
    segments: tuple[MaskedSegment, ...]
    entities: tuple[Entity, ...]

    def segments_json(self) -> list[dict[str, Any]]:
        """`[{"start_s", "end_s", "text"}]` for the kept segments (what `segments_masked` holds)."""
        return [
            {"start_s": seg.start_s, "end_s": seg.end_s, "text": seg.text} for seg in self.segments
        ]


def _project(position: int, entities: Sequence[Entity]) -> int:
    """The masked position of a raw one; strictly inside an entity it is that entity's end."""
    shift = 0
    for entity in entities:
        if entity.raw_end <= position:
            shift = entity.masked_end - entity.raw_end
        elif entity.raw_start < position:
            return entity.masked_end
    return position + shift


def mask_source(
    source: SourceText,
    llm_names: Iterable[str],
    *,
    reference_year: int | None = None,
    pack: LanguagePack,
) -> MaskedTranscript:
    """Mask the source text and project each segment onto the result.

    The placeholder of an entity that spans a segment boundary goes to the segment where it starts,
    so nothing is duplicated or lost.
    """
    masked = mask_text(source.text, llm_names, reference_year=reference_year, pack=pack)
    segments = tuple(
        MaskedSegment(
            seg.start_s,
            seg.end_s,
            masked.text[
                _project(seg.char_start, masked.entities) : _project(seg.char_end, masked.entities)
            ],
        )
        for seg in source.segments
    )
    return MaskedTranscript(masked.text, segments, masked.entities)


class MaskIncomplete(Exception):
    """`verify_masked` found something detectable; `str(exc)` is `mask_incomplete`."""

    def __init__(self) -> None:
        super().__init__("mask_incomplete")


def verify_masked(masked_text: str, year: int | None = None, *, pack: LanguagePack) -> None:
    """Raise `MaskIncomplete` if a detector still finds anything or an address still shows.

    The pack's residue checks do not use the detectors: a gap in them must not pass silently.
    """
    if single_pass_spans(masked_text, year, pack=pack) or pack.has_residue(masked_text):
        raise MaskIncomplete


def _settled(text: str, year: int | None, packs: Sequence[LanguagePack]) -> bool:
    return not any(single_pass_spans(text, year, pack=pack) for pack in packs)


def mask_with_packs(
    text: str, packs: Sequence[LanguagePack], *, reference_year: int | None = None
) -> str:
    """`text` masked with every pack to one shared fixed point, then verified with every pack.

    For a text no single language owns (the complaint summary). No names: there is no name
    detector output for it. A round masks with each pack in order; a placeholder one pack writes
    can make another pack's rules see something (a spoken address next to `[PHONE]`), so rounds
    repeat until no pack's single pass finds anything, at most `MAX_ROUNDS`, else
    `MaskIncomplete`. Then `verify_masked` with each pack (`MaskIncomplete` if one fires). With one
    pack this is that pack's `mask_text` and `verify_masked`.
    """
    if not packs:
        raise ValueError("mask_with_packs needs at least one pack")
    for _ in range(MAX_ROUNDS):
        for pack in packs:
            text = mask_text(text, (), reference_year=reference_year, pack=pack).text
        if _settled(text, reference_year, packs):
            break
    else:
        raise MaskIncomplete
    for pack in packs:
        verify_masked(text, reference_year, pack=pack)
    return text


def _next_start(text: str, cut: int, start: int, overlap: int) -> int:
    """The first word start at or after `cut - overlap`, but always past `start`."""
    position = max(cut - overlap, start + 1)
    while position < cut and not (text[position - 1].isspace() and not text[position].isspace()):
        position += 1
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def chunk_text(text: str, max_chars: int, overlap: int = CHUNK_OVERLAP_CHARS) -> tuple[str, ...]:
    """Pieces of at most `max_chars`, cut at the last whitespace; a longer word is cut hard.

    Consecutive pieces overlap by about `overlap` characters (never more than half a piece), at
    word starts, so a name on a boundary is whole in at least one piece.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    overlap = min(overlap, max_chars // 2)
    pieces: list[str] = []
    start = 0
    while start < len(text):
        if text[start].isspace():
            start += 1
            continue
        end = start + max_chars
        if end < len(text):
            cut = max((i for i in range(start + 1, end + 1) if text[i].isspace()), default=end)
        else:
            cut = len(text)
        pieces.append(text[start:cut].strip())
        start = len(text) if cut >= len(text) else _next_start(text, cut, start, overlap)
    return tuple(pieces)
