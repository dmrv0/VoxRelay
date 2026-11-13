"""Task 5.1: branches the acceptance tests do not reach (builder's unit tests)."""

import pytest
from pydantic import ValidationError

from tests.extract_data import REPLY, day_dict, meeting_dict
from voxrelay.llm.extract_model import DayType, MeetingIntent
from voxrelay.pii.masker import MaskIncomplete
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
    def refuse(text: str, year: int | None = None) -> None:
        raise MaskIncomplete

    monkeypatch.setattr(extract_module, "verify_masked", refuse)

    with pytest.raises(PermanentError) as excinfo:
        _remask(REPLY, 2027)

    assert excinfo.value.error.code == "mask_incomplete"
    assert excinfo.value.__cause__ is None
