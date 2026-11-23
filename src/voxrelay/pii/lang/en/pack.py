"""`ENGLISH`: the English rules behind the `LanguagePack` interface the masker calls (pure).

Every method delegates to the English modules of this package; nothing here adds a rule.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from voxrelay.pii.lang.en.context import context_spans
from voxrelay.pii.lang.en.detect import detect_all, united_with_emails
from voxrelay.pii.lang.en.emails import find_emails
from voxrelay.pii.lang.en.kinds import kind_spans
from voxrelay.pii.lang.en.names import find_patterns, name_fold, name_spans, usable_names
from voxrelay.pii.lang.en.numbers import normalize_numbers
from voxrelay.pii.lang.en.residual import has_email_residue, has_number_residue
from voxrelay.pii.lang.en.temporal import protected_in, protected_ranges, raw_spans
from voxrelay.pii.model import Detector, Patterns, Region, Span, overlaps


@dataclass(frozen=True)
class EnglishPack:
    """The English pack; use the `ENGLISH` instance."""

    code: str = "en"

    def single_pass_spans(self, text: str, year: int | None) -> tuple[Span, ...]:
        """Validated numbers, e-mails, context numbers, NI numbers, postcodes, birth dates and
        addresses, sorted.

        One pass over `text`. `year` is the year of the call (`voxrelay.pii.masker.reference_year`);
        None means "no idea" (`voxrelay.pii.lang.en.kinds`).
        """
        norm = normalize_numbers(text)
        ranges = protected_ranges(norm)
        protected = raw_spans(norm, ranges)
        detected = detect_all(text, norm, ranges)
        plain = normalize_numbers(text, words=False)
        emails = find_emails((norm, plain), detected.validated, protected)
        validated = united_with_emails([*detected.validated, *emails])
        contextual = [
            span
            for span in context_spans(text, validated, detected.leftovers, protected)
            if not overlaps(span.start, span.end, validated)
        ]
        fixed = [*validated, *contextual]
        return tuple(sorted([*fixed, *kind_spans(text, fixed, year, protected)]))

    def protected_spans(self, text: str) -> tuple[Region, ...]:
        """The booking dates and times of `text`, in raw offsets."""
        return protected_in(text)

    def find_patterns(self, text: str) -> Patterns:
        """The names `text` introduces with a pattern (strong ones, weak `I'm X` and spellings)."""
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
        """The length-preserving fold that compares names: the one `name_spans` keys use
        (`voxrelay.pii.lang.en.names.name_fold`: casefold, accents and apostrophes folded)."""
        return name_fold(text)

    def has_residue(self, masked_text: str) -> bool:
        """True if the independent e-mail or number residue check fires on masked text."""
        return has_email_residue(masked_text) or has_number_residue(masked_text)


ENGLISH = EnglishPack()
