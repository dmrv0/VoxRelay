"""Task 8.1 (D1): `DemoIntentExtractor` and the `LLM_PROVIDER=demo` wiring.

The demo extractor exists so a compose drill run with fakes still reaches the CRM: it returns one
constant extraction for every call (a next-week window and a complaint), reading nothing from the
request. All data here is synthetic.
"""

import base64
import json
import socket
import threading
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

import pytest
from pydantic import SecretStr, ValidationError

from tests.support import MANIFEST_PATH, REPO_ROOT
from tests.unit.calendar_fixture import CAL
from voxrelay.config import Settings, load_settings
from voxrelay.llm.demo_extract import DemoIntentExtractor
from voxrelay.llm.extract_model import CallExtraction, ExtractRequest, IntentExtractor
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.queue.model import Step
from voxrelay.scheduling.choose_slot import choose_slot, format_slot_start, not_before
from voxrelay.scheduling.model import ISTANBUL, RequestedWindow, RequestKind
from voxrelay.scheduling.resolve import resolve_request
from voxrelay.steps import (
    build_intent_extractor,
    build_name_detector,
    build_registry,
    close_registry,
)
from voxrelay.steps.extract import ExtractStep
from voxrelay.steps.mask import MaskStep
from voxrelay.stt.model import MODEL_RE, PROVIDER_RE

KEY = SecretStr(base64.b64encode(bytes(range(32))).decode())
CALL_ENDED = datetime(2027, 3, 3, 12, 8, tzinfo=ISTANBUL)  # the last sample call ends a Wednesday
BOOKABLE_THAT_WEEK = 35  # 40 hourly slots Monday..Friday (03-08..03-12) minus the 5 prebooked
DRILL_CALLS = 20
SAMPLE_BOOKINGS = 6  # seven sample calls, one of them truncated and never booked
SUMMARY = "Synthetic demo complaint."
CALL_DURATION_S = 120.0
THREADS = 8
FIRST_ID = "00000000-0000-0000-0000-000000000001"
SECOND_ID = "00000000-0000-0000-0000-000000000002"


def at(month: int, day: int) -> datetime:
    return datetime(2027, month, day, tzinfo=ISTANBUL)


def _request(text: str, recording_id: str = FIRST_ID, language: str = "tr") -> ExtractRequest:
    return ExtractRequest(recording_id=UUID(recording_id), text=text, language=language)


def test_demo_extract_constant_for_any_text() -> None:
    extractor = DemoIntentExtractor()

    first = extractor.extract(_request("Synthetic text one, about nothing in particular."))
    second = extractor.extract(
        _request("A wholly different synthetic text. Salı saat dörtte.", SECOND_ID, "en")
    )

    assert isinstance(first, CallExtraction)
    assert first == second
    assert first.meeting.day.type == "next_week"
    assert first.complaint.present is True


def test_demo_extract_exact_shape() -> None:
    result = DemoIntentExtractor().extract(_request("x"))

    meeting = result.meeting
    assert meeting.kind == "window"
    assert meeting.day.type == "next_week"
    assert (meeting.day.weekday, meeting.day.week_offset) == (None, None)
    assert (meeting.day.day, meeting.day.month) == (None, None)
    assert (meeting.time, meeting.part_of_day, meeting.qualifier) == (None, None, None)
    assert meeting.raw_phrase is None
    assert result.has_meeting is True
    assert result.complaint.present is True
    assert result.complaint.summary == SUMMARY


@pytest.mark.parametrize("text", ["", " ", "\n", "x" * 100_000])
def test_demo_extract_ignores_empty_and_huge_text(text: str) -> None:
    constant = DemoIntentExtractor().extract(_request("reference"))

    assert DemoIntentExtractor().extract(_request(text)) == constant


def test_demo_extract_is_stateless_across_calls_and_instances() -> None:
    extractor = DemoIntentExtractor()
    results = [extractor.extract(_request(f"text {i}", SECOND_ID)) for i in range(5)]
    results.append(DemoIntentExtractor().extract(_request("other")))

    assert all(result == results[0] for result in results)


def test_demo_extract_is_thread_safe() -> None:
    extractor = DemoIntentExtractor()
    outcomes: list[CallExtraction] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(THREADS)

    def work(index: int) -> None:
        try:
            barrier.wait()
            outcomes.append(extractor.extract(_request(f"text {index}")))
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(outcomes) == THREADS
    assert all(outcome == outcomes[0] for outcome in outcomes)


def test_demo_extract_uses_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the demo extractor must not touch the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)

    assert DemoIntentExtractor().extract(_request("x")).has_meeting is True


def test_demo_extract_names_fit_the_extractions_table() -> None:
    extractor: IntentExtractor = DemoIntentExtractor()

    assert (extractor.provider, extractor.model) == ("demo", "demo-extract-1")
    assert PROVIDER_RE.match(extractor.provider) is not None
    assert MODEL_RE.match(extractor.model) is not None
    migration = next(REPO_ROOT.glob("migrations/*extractions*.sql")).read_text()
    assert "provider ~ '^[a-z0-9_]{1,32}$'" in migration  # the CHECK the names were fitted to
    assert "model ~ '^[A-Za-z0-9._:/-]{1,128}$'" in migration


def test_demo_extract_resolves_to_bookable_window() -> None:
    result = DemoIntentExtractor().extract(_request("x"))

    window = resolve_request(result.meeting, CALL_ENDED)

    assert window == RequestedWindow(RequestKind.WINDOW, at(3, 8), at(3, 15))
    assert isinstance(window, RequestedWindow)
    choice = choose_slot(window, CAL, not_before(CALL_ENDED, 0))
    assert choice.start is not None
    assert format_slot_start(choice.start) == "2027-03-08T09:00:00+03:00"


def test_demo_window_has_room_for_every_drill_call() -> None:
    result = DemoIntentExtractor().extract(_request("x"))
    window = resolve_request(result.meeting, CALL_ENDED)
    assert isinstance(window, RequestedWindow)
    assert window.start is not None and window.end is not None
    free = [s for s in CAL if s.available and window.start <= s.start < window.end]
    assert len(free) == BOOKABLE_THAT_WEEK

    taken: list[datetime] = []
    for index in range(DRILL_CALLS):
        # Every call is its own call: recorded at its own time, same constant extraction.
        recorded = CALL_ENDED - timedelta(hours=3) + timedelta(minutes=index)
        own = resolve_request(DemoIntentExtractor().extract(_request("x")).meeting, recorded)
        assert isinstance(own, RequestedWindow)
        choice = choose_slot(own, CAL, not_before(recorded, CALL_DURATION_S), taken)
        assert choice.start is not None, index
        taken.append(choice.start)

    assert len(set(taken)) == DRILL_CALLS
    assert all(window.start <= start < window.end for start in taken)


def test_demo_window_has_room_for_the_sample_calls() -> None:
    """Whatever day (Monday..Wednesday) a sample call is made, next week holds all six bookings."""
    recorded = [
        datetime.fromisoformat(entry["recorded_at"])
        for entry in json.loads(MANIFEST_PATH.read_text())["recordings"]
    ]
    meeting = DemoIntentExtractor().extract(_request("x")).meeting
    windows = {resolve_request(meeting, moment) for moment in recorded}

    assert windows == {RequestedWindow(RequestKind.WINDOW, at(3, 8), at(3, 15))}
    (window,) = windows
    assert isinstance(window, RequestedWindow)
    assert window.start is not None and window.end is not None
    free = [s for s in CAL if s.available and window.start <= s.start < window.end]
    assert len(free) >= SAMPLE_BOOKINGS


def _registry_settings(**extra: Any) -> Settings:
    return Settings(stt_provider="fake", llm_provider="demo", transcript_key=KEY, **extra)


def test_build_registry_demo_uses_demo_extractor_and_fake_names(
    clean_settings_env: pytest.MonkeyPatch,
) -> None:
    registry = build_registry(_registry_settings())

    extract = registry[Step.EXTRACT]
    mask = registry[Step.MASK]
    assert isinstance(extract, ExtractStep)
    assert isinstance(extract.extractor, DemoIntentExtractor)
    assert isinstance(mask, MaskStep)
    assert isinstance(mask.names, FakeNameDetector)
    assert set(registry) == {Step.TRANSCRIBE, Step.MASK, Step.EXTRACT, Step.CRM_SYNC}


def test_build_demo_directly(clean_settings_env: pytest.MonkeyPatch) -> None:
    settings = Settings(stt_provider="fake", llm_provider="demo")

    assert isinstance(build_intent_extractor(settings), DemoIntentExtractor)
    assert isinstance(build_name_detector(settings), FakeNameDetector)


def test_demo_needs_no_model_names(clean_settings_env: pytest.MonkeyPatch) -> None:
    """Like `fake`, `demo` calls no model: a model name the table would refuse is not checked."""
    settings = Settings(
        stt_provider="fake", llm_provider="demo", llm_model="bad model", llm_name_model="bad name"
    )

    assert isinstance(build_intent_extractor(settings), DemoIntentExtractor)
    assert isinstance(build_name_detector(settings), FakeNameDetector)


def test_other_providers_unchanged(clean_settings_env: pytest.MonkeyPatch) -> None:
    from voxrelay.llm.fake_extract import FakeIntentExtractor  # noqa: PLC0415
    from voxrelay.llm.groq import GroqIntentExtractor  # noqa: PLC0415

    assert isinstance(build_intent_extractor(Settings(llm_provider="fake")), FakeIntentExtractor)
    assert isinstance(build_intent_extractor(Settings(llm_provider="groq")), GroqIntentExtractor)


def test_close_registry_skips_demo_extractor(clean_settings_env: pytest.MonkeyPatch) -> None:
    close_registry(build_registry(_registry_settings()))  # no `close` on the demo extractor


def test_llm_provider_accepts_demo(clean_settings_env: pytest.MonkeyPatch) -> None:
    clean_settings_env.setenv("LLM_PROVIDER", "demo")
    clean_settings_env.setenv("STT_PROVIDER", "fake")

    assert load_settings().llm_provider == "demo"
    assert Settings(stt_provider="fake", llm_provider="demo").llm_provider == "demo"


@pytest.mark.parametrize("value", ["gemini", "DEMO", "demo ", "openai", "fake2"])
def test_llm_provider_rejects_unknown(clean_settings_env: pytest.MonkeyPatch, value: str) -> None:
    with pytest.raises(ValidationError):
        Settings(llm_provider=value)  # type: ignore[arg-type]
    clean_settings_env.setenv("LLM_PROVIDER", value)
    with pytest.raises(ValidationError):
        load_settings()


@pytest.mark.parametrize("value", ["groq", "fake", "demo"])
def test_llm_provider_still_accepts_known(
    clean_settings_env: pytest.MonkeyPatch, value: str
) -> None:
    clean_settings_env.setenv("LLM_PROVIDER", value)
    clean_settings_env.setenv("STT_PROVIDER", "fake")

    assert load_settings().llm_provider == value


def test_compose_and_env_example_mention_demo() -> None:
    compose = (REPO_ROOT / "docker-compose.yml").read_text()
    env_example = (REPO_ROOT / ".env.example").read_text()

    compose_comments = [x for x in compose.splitlines() if x.strip().startswith("#")]
    assert any("demo" in line for line in compose_comments)
    example_comments = [x for x in env_example.splitlines() if x.strip().startswith("#")]
    assert any("demo" in line for line in example_comments)
