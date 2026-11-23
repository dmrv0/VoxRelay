"""The `NameDetector` protocol and the shape of its answer (pure).

A detector gets text in which numbers and e-mails are already placeholders (`premask_for_llm`)
and returns the names of people it finds, exactly as written. Nothing here is ever logged: the
request's `repr` hides the text and validation errors hide their input.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

NAMES_SCHEMA_NAME: Final = "person_names"
NAMES_JSON_SCHEMA: Final[Mapping[str, Any]] = {
    "type": "object",
    "properties": {"names": {"type": "array", "items": {"type": "string"}}},
    "required": ["names"],
    "additionalProperties": False,
}
_TURKISH_NAMES_PROMPT: Final = (
    "You find the names of people in a transcript of a Turkish customer-service phone call. "
    "Return every first name and surname of a person exactly as written in the text, without "
    'suffixes (for "Ahmet\'in" return "Ahmet"). Do not return company or brand names, places, '
    "days, months, titles such as Bey or Hanım, or the placeholders in square brackets. "
    "Return an empty list if there are none."
)
_ENGLISH_NAMES_PROMPT: Final = (
    "You find the names of people in a transcript of an English customer-service phone call. "
    "Return every first name and surname of a person exactly as written in the text, without "
    'the possessive \'s (for "Oliver\'s" return "Oliver"). Do not return company or brand names, '
    "places, days, months, titles such as Mr, Mrs, Ms or Dr, or the placeholders in square "
    "brackets. Return an empty list if there are none."
)
# The system prompt by language pack code (`voxrelay.pii.lang`); every supported pack has one.
NAMES_SYSTEM_PROMPTS: Final[Mapping[str, str]] = MappingProxyType(
    {"tr": _TURKISH_NAMES_PROMPT, "en": _ENGLISH_NAMES_PROMPT}
)


def names_prompt(code: str) -> str:
    """The name-detection system prompt for a pack code (`tr`, `en`); `KeyError` for any other."""
    return NAMES_SYSTEM_PROMPTS[code]


@dataclass(frozen=True)
class NameRequest:
    """One chunk of pre-masked text. `recording_id` is for tracing only, never a cache key."""

    recording_id: UUID
    text: str = field(repr=False)
    language: str


class NameDetector(Protocol):
    """Finds person names. Failures it understands are raised as `StepError` subclasses."""

    @property
    def provider(self) -> str:
        """`fake` or `groq`."""

    @property
    def model(self) -> str:
        """The model name."""

    def detect_names(self, request: NameRequest) -> tuple[str, ...]:
        """Names found in `request.text`, as written."""


class NamesReply(BaseModel):
    """The JSON document the model must answer with."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    names: list[str] = Field(max_length=500)
