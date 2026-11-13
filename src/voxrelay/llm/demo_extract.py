"""A constant `IntentExtractor` for the compose drills (`LLM_PROVIDER=demo`).

Demo only, and not a fallback for a real model: it never reads the request. Every call gets the
same answer, a next-week window and a short synthetic complaint, so a drill run with fake speech
recognition still reaches the CRM. Each recording still makes its own call, and nothing is keyed
by content, id or dataset. It holds no state and never touches the network.
"""

from typing import Final

from voxrelay.llm.extract_model import CallExtraction, ExtractRequest

DEMO_EXTRACT_PROVIDER: Final = "demo"
DEMO_EXTRACT_MODEL: Final = "demo-extract-1"
DEMO_COMPLAINT_SUMMARY: Final = "Synthetic demo complaint."

_DEMO_EXTRACTION: Final = CallExtraction.model_validate(
    {
        "meeting": {
            "kind": "window",
            "day": {
                "type": "next_week",
                "weekday": None,
                "week_offset": None,
                "day": None,
                "month": None,
            },
            "time": None,
            "part_of_day": None,
            "qualifier": None,
            "raw_phrase": None,
        },
        "complaint": {"present": True, "summary": DEMO_COMPLAINT_SUMMARY},
    }
)


class DemoIntentExtractor:
    """`IntentExtractor` whose answer is fixed: the request is ignored."""

    @property
    def provider(self) -> str:
        return DEMO_EXTRACT_PROVIDER

    @property
    def model(self) -> str:
        return DEMO_EXTRACT_MODEL

    def extract(self, request: ExtractRequest) -> CallExtraction:
        """The same extraction for every request (immutable, so safe to share)."""
        return _DEMO_EXTRACTION
