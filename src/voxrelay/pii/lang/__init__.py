"""Language packs: the rules the shared masking engine runs, picked by a recording's language.

A pack holds every rule that depends on a language (number words, names, booking dates, keyword
context, spoken e-mails, residue checks); the engine (`voxrelay.pii.masker`) only calls it through
`LanguagePack`. `pack_for` picks the pack by the primary subtag of a language tag, in any case
(`tr`, `TR`, `tr-TR`; `en`, `en-GB`). Any other language raises `UnsupportedLanguage`: a text is
never masked with the rules of another language. A pack never imports another pack; only this
registry imports them.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Protocol

from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.model import Detector, Patterns, Region, Span


class LanguagePack(Protocol):
    """What the masking engine needs from a language."""

    @property
    def code(self) -> str:
        """The primary language subtag the pack serves (`tr`, `en`)."""

    def single_pass_spans(self, text: str, year: int | None) -> tuple[Span, ...]:
        """One deterministic pass (numbers, e-mails, context, kinds) over `text`, sorted."""

    def protected_spans(self, text: str) -> tuple[Region, ...]:
        """Booking dates and times of `text`, in raw offsets."""

    def find_patterns(self, text: str) -> Patterns:
        """Strong names and weak hits that the pack's patterns introduce in `text`."""

    def usable_names(self, candidates: Iterable[str]) -> tuple[str, ...]:
        """Name detector output reduced to the name parts worth masking."""

    def name_spans(
        self, text: str, names: Iterable[str], detector: Detector, *, exclude: Sequence[Span]
    ) -> tuple[Span, ...]:
        """Every occurrence of every name in `text`; none overlaps another or `exclude`."""

    def fold(self, text: str) -> str:
        """A length-preserving casefold, the key names are deduplicated by."""

    def has_residue(self, masked_text: str) -> bool:
        """True if the pack's independent residue checks (e-mail, number) fire on masked text."""


# The one definition of the refusal: `UnsupportedLanguage` here, the `permanent` error of the
# steps (`voxrelay.steps.base.require_pack`) and of the LLM adapter (`voxrelay.llm.groq`).
LANGUAGE_UNSUPPORTED: Final = "language_unsupported"
LANGUAGE_UNSUPPORTED_MESSAGE: Final = "language not supported"


class UnsupportedLanguage(Exception):
    """No pack serves the language; `str(exc)` is `language_unsupported` (never the value)."""

    def __init__(self) -> None:
        super().__init__(LANGUAGE_UNSUPPORTED)


_PACKS: Final[Mapping[str, LanguagePack]] = {TURKISH.code: TURKISH, ENGLISH.code: ENGLISH}
SUPPORTED: Final[tuple[str, ...]] = tuple(_PACKS)


def pack_for(language: str) -> LanguagePack:
    """The pack for a language tag's primary subtag, any case; `UnsupportedLanguage` if none."""
    pack = _PACKS.get(language.split("-", 1)[0].lower())
    if pack is None:
        raise UnsupportedLanguage
    return pack
