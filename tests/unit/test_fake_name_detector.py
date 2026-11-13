"""Task 4.2: the scripted fake `NameDetector` (no network, fictional names)."""

import threading
from uuid import UUID

import pytest

from voxrelay.llm.fake import FAKE_NAMES_MODEL, FAKE_NAMES_PROVIDER, FakeNameDetector
from voxrelay.llm.model import NameRequest
from voxrelay.queue.errors import TransientError

REC_A = UUID(int=1)
REC_B = UUID(int=2)
MARKER = "SENTETIKMARKERQX"
CALLS_IN_THREADS = 40


def _request(recording: UUID = REC_A, text: str = "Merhaba") -> NameRequest:
    return NameRequest(recording_id=recording, text=text, language="tr")


def test_constants_and_identity() -> None:
    detector = FakeNameDetector()

    assert (FAKE_NAMES_PROVIDER, FAKE_NAMES_MODEL) == ("fake", "fake-names-1")
    assert (detector.provider, detector.model) == ("fake", "fake-names-1")


def test_fake_default_and_script() -> None:
    assert FakeNameDetector().detect_names(_request()) == ()
    detector = FakeNameDetector([("Lale",), TransientError("http_503")])

    assert detector.detect_names(_request(REC_A)) == ("Lale",)
    with pytest.raises(TransientError) as excinfo:
        detector.detect_names(_request(REC_A))
    assert excinfo.value.error.code == "http_503"
    assert detector.detect_names(_request(REC_B)) == ()

    assert detector.call_count() == 3  # noqa: PLR2004
    assert detector.call_count(REC_A) == 2  # noqa: PLR2004
    assert detector.call_count(REC_B) == 1
    assert [call.recording_id for call in detector.calls] == [REC_A, REC_A, REC_B]


def test_on_call_overrides_the_script_for_that_call() -> None:
    def hook(request: NameRequest) -> tuple[str, ...] | None:
        return ("Hook",) if request.recording_id == REC_B else None

    detector = FakeNameDetector([("Scripted",), ("Second",)], on_call=hook)

    assert detector.detect_names(_request(REC_B)) == ("Hook",)  # script untouched
    assert detector.detect_names(_request(REC_A)) == ("Scripted",)
    assert detector.detect_names(_request(REC_A)) == ("Second",)


def test_calls_is_a_copy_and_requests_are_recorded() -> None:
    detector = FakeNameDetector()
    detector.detect_names(_request(text="abc"))

    calls = detector.calls
    calls.clear()

    assert len(detector.calls) == 1
    assert detector.calls[0].text == "abc"
    assert detector.calls[0].language == "tr"


def test_repr_of_a_request_hides_the_text() -> None:
    assert MARKER not in repr(_request(text=MARKER))


def test_thread_safe_counting() -> None:
    detector = FakeNameDetector()

    def work() -> None:
        for _ in range(CALLS_IN_THREADS):
            detector.detect_names(_request())

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert detector.call_count() == 4 * CALLS_IN_THREADS
