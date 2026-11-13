"""Task 5.1: the scripted fake `IntentExtractor` (no network, fictional text)."""

import threading
from uuid import UUID

import pytest

from tests.extract_data import MARKER, REPLY, no_meeting_no_complaint
from voxrelay.llm.extract_model import CallExtraction, ExtractRequest
from voxrelay.llm.fake_extract import FakeIntentExtractor
from voxrelay.queue.errors import TransientError

REC_A = UUID(int=1)
REC_B = UUID(int=2)
CALLS_IN_THREADS = 40


def _request(recording: UUID = REC_A, text: str = "Merhaba") -> ExtractRequest:
    return ExtractRequest(recording_id=recording, text=text, language="tr")


def test_identity() -> None:
    extractor = FakeIntentExtractor()

    assert (extractor.provider, extractor.model) == ("fake", "fake-extract-1")


def test_default_and_script() -> None:
    assert FakeIntentExtractor().extract(_request()) == CallExtraction.empty()
    extractor = FakeIntentExtractor([REPLY, TransientError("http_503")])

    assert extractor.extract(_request(REC_A)) == REPLY
    with pytest.raises(TransientError) as excinfo:
        extractor.extract(_request(REC_A))
    assert excinfo.value.error.code == "http_503"
    assert extractor.extract(_request(REC_B)) == CallExtraction.empty()

    assert extractor.call_count() == 3  # noqa: PLR2004
    assert extractor.call_count(REC_A) == 2  # noqa: PLR2004
    assert extractor.call_count(REC_B) == 1
    assert [call.recording_id for call in extractor.calls] == [REC_A, REC_A, REC_B]


def test_on_call_overrides_the_script_for_that_call() -> None:
    other = no_meeting_no_complaint()

    def hook(request: ExtractRequest) -> CallExtraction | None:
        return other if request.recording_id == REC_B else None

    extractor = FakeIntentExtractor([REPLY], on_call=hook)

    assert extractor.extract(_request(REC_B)) == other  # the script is untouched
    assert extractor.extract(_request(REC_A)) == REPLY


def test_calls_is_a_copy_and_requests_are_recorded() -> None:
    extractor = FakeIntentExtractor()
    extractor.extract(_request(text="abc"))

    calls = extractor.calls
    calls.clear()

    assert len(extractor.calls) == 1
    assert (extractor.calls[0].text, extractor.calls[0].language) == ("abc", "tr")
    assert MARKER not in repr(_request(text=MARKER))


def test_thread_safe_counting() -> None:
    extractor = FakeIntentExtractor()

    def work() -> None:
        for _ in range(CALLS_IN_THREADS):
            extractor.extract(_request())

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert extractor.call_count() == 4 * CALLS_IN_THREADS
