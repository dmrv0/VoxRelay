"""English language pack: the name and extraction prompts by pack code, and which one Groq sends.

The Turkish prompts are compared with their literal text from before the English pack: a byte
changed there changes every Turkish call. Real LLMs are never called (`httpx.MockTransport`).
"""

from typing import Final
from uuid import UUID

import pytest
from pydantic import SecretStr

from tests.extract_data import REPLY
from tests.fakes.groq_chat import (
    KEY,
    chat_recorder,
    extract_recorder,
    extraction_reply,
    sent_body,
)
from tests.fakes.groq_http import Recorder
from voxrelay.llm.extract_model import (
    EXTRACTION_SYSTEM_PROMPTS,
    EXTRACTOR_VERSION,
    ExtractRequest,
    extraction_prompt,
)
from voxrelay.llm.groq import GroqChat, GroqIntentExtractor, GroqNameDetector
from voxrelay.llm.model import NAMES_SYSTEM_PROMPTS, NameRequest, names_prompt
from voxrelay.pii.lang import SUPPORTED
from voxrelay.queue.errors import PermanentError

TURKISH_NAMES_PROMPT: Final = (
    "You find the names of people in a transcript of a Turkish customer-service phone call. "
    "Return every first name and surname of a person exactly as written in the text, without "
    'suffixes (for "Ahmet\'in" return "Ahmet"). Do not return company or brand names, places, '
    "days, months, titles such as Bey or Hanım, or the placeholders in square brackets. "
    "Return an empty list if there are none."
)
TURKISH_EXTRACTION_PROMPT: Final = (
    "You read a transcript of a Turkish customer-service phone call in which personal data was "
    "replaced by placeholders such as [NAME] and [PHONE]. Report two things as JSON. "
    "1) The meeting the caller and the agent agreed on, if any. Report the FINAL time they "
    "settled on, not the first one floated. Say the day as spoken (today, tomorrow, a weekday, "
    "a date, next week) and never invent a date. Day fields: `week_offset` is null for a bare "
    "weekday (the next such day after today) and 1 for haftaya or gelecek hafta; `day_after` is "
    "obur gun (the day after tomorrow); `this_week` is bu hafta and `next_week` is haftaya "
    "without a weekday; for a date give its `day` and `month` as numbers (month null if not "
    "said). Give `time` as HH:MM exactly as said "
    "(saat uc is 03:00; do not guess am/pm). Use `part_of_day` for sabah, ogle, ogleden sonra "
    "or aksam, `qualifier` for 'at', 'after' or 'before', and `raw_phrase` for the words that "
    "state the time. Use kind `exact` for a specific time, `window` for a day or part of a day, "
    "`asap` for as soon as possible, and `none` when no meeting was agreed (all other meeting "
    "fields null, day type none). "
    "2) A complaint, present only for a grievance about the product or service: a summary of "
    "one or two English sentences with no names or numbers (placeholders may stay). "
    "Otherwise present is false and summary is null."
)
# Each sentence is one mapping the design's "LLM prompts" section prescribes.
ENGLISH_EXTRACTION_RULES: Final = (
    "next Tuesday, this Tuesday or Tuesday alone is a bare weekday: `week_offset` null",
    "`week_offset` is 1 for Tuesday next week or next week Tuesday",
    "`weeks_after` is 1 for a week on Tuesday, Tuesday week or a week from Tuesday",
    "2 for a fortnight on Tuesday",
    "`weeks_after` null otherwise",
    "`next_week` is next week without a weekday",
    "`day_after` is the day after tomorrow",
    "`this_week` is this week",
    "4 pm is 16:00",
    "7 am is 07:00 with `part_of_day` morning",
    "four with no am or pm is 04:00",
    "half past two is 02:30",
    "quarter to five is 04:45",
    "noon is 12:00",
    "Use `part_of_day` for morning, noon, afternoon or evening",
    "one or two English sentences with no names or numbers",
)
EXTRACTOR_VERSION_WITH_ENGLISH = 4  # 3: English prompt; 4: weeks_after


def _names(recorder: Recorder) -> GroqNameDetector:
    return GroqNameDetector(GroqChat(SecretStr(KEY), transport=recorder.transport()))


def _extractor(recorder: Recorder) -> GroqIntentExtractor:
    return GroqIntentExtractor(GroqChat(SecretStr(KEY), transport=recorder.transport()))


def _system(recorder: Recorder) -> str:
    (sent,) = recorder.requests
    messages = sent_body(sent)["messages"]
    assert messages[0]["role"] == "system"
    content = messages[0]["content"]
    assert isinstance(content, str)
    return content


def test_turkish_prompts_are_unchanged() -> None:
    assert names_prompt("tr") == TURKISH_NAMES_PROMPT
    assert extraction_prompt("tr") == TURKISH_EXTRACTION_PROMPT


def test_every_supported_pack_and_english_have_both_prompts() -> None:
    assert set(NAMES_SYSTEM_PROMPTS) == set(EXTRACTION_SYSTEM_PROMPTS) == {"tr", "en"}
    assert set(SUPPORTED) <= set(NAMES_SYSTEM_PROMPTS)


def test_english_names_prompt() -> None:
    prompt = names_prompt("en")

    for phrase in (
        "an English customer-service phone call",
        "exactly as written",
        "without the possessive 's",
        'for "Oliver\'s" return "Oliver"',
        "titles such as Mr, Mrs, Ms or Dr",
        "company or brand names, places, days, months",
        "the placeholders in square brackets",
        "Return an empty list if there are none.",
    ):
        assert phrase in prompt, phrase
    assert "Turkish" not in prompt


def test_english_extraction_prompt_states_each_mapping() -> None:
    prompt = extraction_prompt("en")

    for phrase in ENGLISH_EXTRACTION_RULES:
        assert phrase in prompt, phrase
    for phrase in ("english", "[name]", "final", "hh:mm", "invent", "`raw_phrase`"):
        assert phrase in prompt.lower(), phrase
    assert "Turkish" not in prompt
    assert EXTRACTOR_VERSION == EXTRACTOR_VERSION_WITH_ENGLISH


@pytest.mark.parametrize("language", ["tr", "TR", "tr-TR"])
def test_groq_sends_the_turkish_prompts_for_turkish(language: str) -> None:
    names, extract = chat_recorder(), extract_recorder(extraction_reply(REPLY.model_dump_json()))

    _names(names).detect_names(NameRequest(UUID(int=1), "metin", language))
    _extractor(extract).extract(ExtractRequest(UUID(int=1), "metin", language))

    assert _system(names) == TURKISH_NAMES_PROMPT
    assert _system(extract) == TURKISH_EXTRACTION_PROMPT


def test_groq_sends_the_english_prompts_for_english() -> None:
    names, extract = chat_recorder(), extract_recorder(extraction_reply(REPLY.model_dump_json()))

    _names(names).detect_names(NameRequest(UUID(int=1), "text", "en-GB"))
    _extractor(extract).extract(ExtractRequest(UUID(int=1), "text", "en-GB"))

    assert _system(names) == names_prompt("en")
    assert _system(extract) == extraction_prompt("en")


def test_groq_refuses_an_unsupported_language_without_a_request() -> None:
    names, extract = chat_recorder(), extract_recorder()

    with pytest.raises(PermanentError) as name_error:
        _names(names).detect_names(NameRequest(UUID(int=1), "text", "xq-SECRETVALUE"))
    with pytest.raises(PermanentError) as extract_error:
        _extractor(extract).extract(ExtractRequest(UUID(int=1), "text", "xq-SECRETVALUE"))

    for error in (name_error.value, extract_error.value):
        assert (error.error.code, error.error.message) == (
            "language_unsupported",
            "language not supported",
        )
        assert "SECRETVALUE" not in repr(error)
        assert error.__cause__ is None
        assert error.__context__ is None
    assert names.requests == extract.requests == []
