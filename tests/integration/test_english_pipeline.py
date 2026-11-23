"""An English recording through the real transcribe, mask and extract steps (fakes, no network).

The recording is tagged `en-GB`; the fake STT answers a fictional English call with planted test
values (NANP `555-01xx`, the `4111...` test card, an `example.com` address, a made-up name and
street). The mask step must use the English pack, the extract step must ask in English and the
Groq adapter must send the English prompt for that request.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Final
from uuid import UUID

import pytest
from pydantic import SecretStr

from tests.extract_data import reply
from tests.fakes.groq_chat import KEY, extract_recorder, extraction_reply, sent_body
from tests.integration.extract_fixtures import complaint_rows, extraction_of, run_extract
from tests.integration.mask_fixtures import entity_rows, run_mask, transcript_row
from tests.integration.probes import leaked
from tests.integration.queue_fixtures import job_row
from tests.integration.sqlutil import Conn
from tests.integration.transcribe_fixtures import default_wav, ingest_files, run_transcribe
from voxrelay.llm.extract_model import extraction_prompt
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.llm.fake_extract import FakeIntentExtractor
from voxrelay.llm.groq import GroqChat, GroqIntentExtractor
from voxrelay.queue.model import Outcome
from voxrelay.stt.fake import FakeSTT
from voxrelay.stt.model import Segment, Transcript

pytestmark = pytest.mark.db

SECONDS: Final = 4.0
CALL: Final = (
    "Hi, my name is Oliver Brandt. My number is two one two, five five five, oh one four seven. "
    "The email is oliver dot brandt at example dot com. The card number is 4111 1111 1111 1111. "
    "I live at 42 Larchmont Road. I was charged twice. Can we do next Tuesday at four pm?"
)
NEEDLES: Final = (
    "Oliver",
    "Brandt",
    "two one two",
    "oh one four seven",
    "example",
    "4111",
    "Larchmont",
    "42",
)
SUMMARY: Final = "Mr Brandt was charged twice; call back on 212 555 0147."
PHRASE: Final = "next Tuesday at four pm"


def _english_call() -> Transcript:
    segment = Segment(start_s=0.0, end_s=SECONDS, text=CALL)
    return Transcript(text=CALL, segments=(segment,), language="en", duration_s=SECONDS)


def _masked_english(
    app: Conn, admin: Conn, connect: Callable[[], Conn], tmp_path: Path
) -> tuple[UUID, UUID, FakeNameDetector]:
    ing = ingest_files(app, admin, tmp_path, {"call_001": default_wav()})
    admin.execute("UPDATE recordings SET language = 'en-GB'")
    stt = FakeSTT([_english_call()])
    assert run_transcribe(app, connect, stt, ing.base_dir).outcome is Outcome.OK
    detector = FakeNameDetector([("Oliver Brandt",)])
    assert run_mask(app, connect, detector).outcome is Outcome.OK
    assert [call.language for call in stt.calls] == ["en"]
    return ing.recordings["call_001"], ing.jobs["call_001"], detector


def test_an_english_recording_is_masked_with_the_english_pack(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    recording, _, detector = _masked_english(app_conn, admin_conn, connect_app, tmp_path)

    row = transcript_row(admin_conn, recording)
    masked = row["masked_text"]
    assert row["language"] == "en-GB"
    assert leaked(masked, NEEDLES) == []
    for tag in ("[NAME]", "[PHONE]", "[EMAIL]", "[CARD]", "[ADDRESS]"):
        assert tag in masked
    assert "I was charged twice. Can we do next Tuesday at four pm?" in masked
    assert {call.language for call in detector.calls} == {"en"}
    assert {entity["type"] for entity in entity_rows(admin_conn)} >= {
        "NAME",
        "PHONE",
        "EMAIL",
        "CARD",
        "ADDRESS",
    }


def test_an_english_recording_is_extracted_in_english(
    admin_conn: Conn, app_conn: Conn, connect_app: Callable[[], Conn], tmp_path: Path
) -> None:
    recording, job_id, _ = _masked_english(app_conn, admin_conn, connect_app, tmp_path)
    masked = transcript_row(admin_conn, recording)["masked_text"]
    extractor = FakeIntentExtractor([reply(summary=SUMMARY, phrase=PHRASE)])

    outcome = run_extract(app_conn, connect_app, extractor)

    assert outcome.outcome is Outcome.OK
    (request,) = extractor.calls
    assert (request.language, request.text) == ("en", masked)
    row = extraction_of(admin_conn, recording)
    stored = row["complaint_summary"]
    assert leaked(stored, ("Brandt", "212", "555", "0147")) == []
    assert "[PHONE]" in stored
    assert row["intent"]["meeting"]["raw_phrase"] == PHRASE
    (complaint,) = complaint_rows(admin_conn)
    assert complaint["summary"] == stored
    assert job_row(admin_conn, job_id)["step"] == "crm_sync"
    recorder = extract_recorder(extraction_reply(reply().model_dump_json()))
    GroqIntentExtractor(GroqChat(SecretStr(KEY), transport=recorder.transport())).extract(request)
    (sent,) = recorder.requests
    messages = sent_body(sent)["messages"]
    assert messages[0]["content"] == extraction_prompt("en")
    assert masked in messages[1]["content"]
