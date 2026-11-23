"""Task 5.1: branches the acceptance tests do not reach (builder's unit tests)."""

import dataclasses
from collections.abc import Sequence

import pytest
from pydantic import ValidationError

from tests.extract_data import PHRASE, REPLY, SUMMARY, day_dict, meeting_dict, reply
from voxrelay.llm.extract_model import DayType, MeetingIntent
from voxrelay.pii.lang import LanguagePack
from voxrelay.pii.lang.en.pack import ENGLISH
from voxrelay.pii.lang.tr.pack import TURKISH
from voxrelay.pii.masker import MaskIncomplete, mask_text, mask_with_packs
from voxrelay.queue.errors import PermanentError
from voxrelay.steps import extract as extract_module
from voxrelay.steps.extract import _remask


@pytest.mark.parametrize(
    "day",
    [
        pytest.param(day_dict(type=DayType.TOMORROW.value, week_offset=1), id="offset-no-weekday"),
        pytest.param(day_dict(type=DayType.TODAY.value, month=11), id="month-not-a-date"),
    ],
)
def test_day_fields_belong_to_their_type(day: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MeetingIntent.model_validate(meeting_dict(kind="asap", day=day))


def test_incomplete_remask_is_permanent(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(
        text: str, packs: Sequence[LanguagePack], *, reference_year: int | None = None
    ) -> str:
        raise MaskIncomplete

    monkeypatch.setattr(extract_module, "mask_with_packs", refuse)

    with pytest.raises(PermanentError) as excinfo:
        _remask(REPLY, 2027, TURKISH)

    assert excinfo.value.error.code == "mask_incomplete"
    assert excinfo.value.__cause__ is None


def test_the_summary_packs_are_turkish_then_english() -> None:
    assert extract_module._SUMMARY_PACKS == (TURKISH, ENGLISH)


def test_an_english_phone_and_email_in_a_turkish_calls_summary_are_masked() -> None:
    summary = (
        "Customer asks to be called on two one two, five five five, oh one four seven "
        "or written to at oliver dot brandt at example dot org about a double charge."
    )
    extraction = reply(summary=summary)

    masked = _remask(extraction, 2027, TURKISH).complaint.summary

    assert masked is not None
    assert "[PHONE]" in masked
    assert "[EMAIL]" in masked
    for value in ("two one two", "oh one four seven", "brandt", "example"):
        assert value not in masked
    assert masked.endswith("about a double charge.")


def test_a_turkish_summary_masks_as_before() -> None:
    summary = "Customer Zeynep Kaya, phone 0532 123 45 67, TC 10000000146, was billed twice."

    masked = _remask(reply(summary=summary), 2027, TURKISH).complaint.summary

    assert masked == mask_text(summary, (), reference_year=2027, pack=TURKISH).text
    assert masked == "Customer Zeynep Kaya, phone [PHONE], TC [TCKN], was billed twice."


def test_summary_goes_through_every_summary_pack_and_the_phrase_through_the_call_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = dataclasses.replace(TURKISH, code="s1"), dataclasses.replace(TURKISH, code="s2")
    call = dataclasses.replace(TURKISH, code="c1")
    seen: list[tuple[str, tuple[str, ...], int | None]] = []

    def spy(text: str, packs: Sequence[LanguagePack], *, reference_year: int | None = None) -> str:
        kind = "summary" if text == SUMMARY else "phrase"
        seen.append((kind, tuple(pack.code for pack in packs), reference_year))
        return mask_with_packs(text, packs, reference_year=reference_year)

    monkeypatch.setattr(extract_module, "_SUMMARY_PACKS", (first, second))
    monkeypatch.setattr(extract_module, "mask_with_packs", spy)

    result = _remask(REPLY, 2027, call)

    assert seen == [("summary", ("s1", "s2"), 2027), ("phrase", ("c1",), 2027)]
    assert (result.complaint.summary, result.meeting.raw_phrase) == (SUMMARY, PHRASE)


def test_a_value_english_reveals_to_turkish_in_a_summary_is_masked() -> None:
    summary = "mail şunu söyledi 1 2 3 4 5 6 7 8 9 10 gmail nokta com"

    masked = _remask(reply(summary=summary), 2026, TURKISH).complaint.summary

    assert masked == mask_with_packs(summary, (TURKISH, ENGLISH), reference_year=2026)
    assert masked is not None
    assert "gmail" not in masked
