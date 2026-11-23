"""`TURKISH`: the Turkish rules behind the `LanguagePack` interface the masker calls (pure).

Every method delegates to the Turkish modules of this package; nothing here adds a rule.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from voxrelay.pii.lang.tr.context import context_spans
from voxrelay.pii.lang.tr.detect import detect_all
from voxrelay.pii.lang.tr.kinds import kind_spans
from voxrelay.pii.lang.tr.names import find_patterns, name_spans, usable_names
from voxrelay.pii.lang.tr.numbers import normalize_numbers
from voxrelay.pii.lang.tr.residual import has_email_residue, has_number_residue
from voxrelay.pii.lang.tr.temporal import protected_in, protected_ranges, raw_spans
from voxrelay.pii.model import Detector, Patterns, Region, Span, overlaps
from voxrelay.pii.text import ascii_fold


@dataclass(frozen=True)
class TurkishPack:
    """The Turkish pack; use the `TURKISH` instance."""

    code: str = "tr"

    def single_pass_spans(self, text: str, year: int | None) -> tuple[Span, ...]:
        """E-mails, validated numbers, context numbers, plates, birth dates and addresses, sorted.

        One pass over `text`. `year` is the year of the call (`voxrelay.pii.masker.reference_year`);
        None means "no idea" (`voxrelay.pii.lang.tr.kinds`).
        """
        norm = normalize_numbers(text)
        ranges = protected_ranges(norm)
        protected = raw_spans(norm, ranges)
        detected = detect_all(text, norm, ranges)
        contextual = [
            span
            for span in context_spans(text, detected.validated, detected.leftovers, protected)
            if not overlaps(span.start, span.end, detected.validated)
        ]
        fixed = [*detected.validated, *contextual]
        return tuple(sorted([*fixed, *kind_spans(text, fixed, year, protected)]))

    def protected_spans(self, text: str) -> tuple[Region, ...]:
        """The booking dates and times of `text`, in raw offsets."""
        return protected_in(text)

    def find_patterns(self, text: str) -> Patterns:
        """The names `text` introduces with a pattern (strong ones and weak `ben X` hits)."""
        return find_patterns(text)

    def usable_names(self, candidates: Iterable[str]) -> tuple[str, ...]:
        """Name detector output reduced to name parts."""
        return usable_names(candidates)

    def name_spans(
        self, text: str, names: Iterable[str], detector: Detector, *, exclude: Sequence[Span]
    ) -> tuple[Span, ...]:
        """Every occurrence of every name outside `exclude`."""
        return name_spans(text, names, detector, exclude=exclude)

    def fold(self, text: str) -> str:
        """The length-preserving Turkish fold used to compare names (`ascii_fold`)."""
        return ascii_fold(text)

    def has_residue(self, masked_text: str) -> bool:
        """True if the independent e-mail or number residue check fires on masked text."""
        return has_email_residue(masked_text) or has_number_residue(masked_text)


TURKISH = TurkishPack()
