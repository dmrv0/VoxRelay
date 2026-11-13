"""Pipeline steps and the registry the worker runs them from."""

from pathlib import Path

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.config import ConfigError, Settings
from voxrelay.crm.client import CrmClient
from voxrelay.crm.limiter import PostgresRateLimiter, crm_resource
from voxrelay.crypto import TranscriptCipher
from voxrelay.db.connect import connect
from voxrelay.llm.demo_extract import DemoIntentExtractor
from voxrelay.llm.extract_model import IntentExtractor
from voxrelay.llm.fake import FakeNameDetector
from voxrelay.llm.fake_extract import FakeIntentExtractor
from voxrelay.llm.groq import GroqChat, GroqIntentExtractor, GroqNameDetector
from voxrelay.llm.model import NameDetector
from voxrelay.queue.model import Step
from voxrelay.steps.base import Registry
from voxrelay.steps.crm_sync import CrmSyncStep
from voxrelay.steps.extract import ExtractStep
from voxrelay.steps.mask import MaskStep
from voxrelay.steps.transcribe import DEFAULT_AUDIO_BASE_DIR, TranscribeStep
from voxrelay.stt.fake import FakeSTT
from voxrelay.stt.groq import GroqSTT
from voxrelay.stt.local import LocalSTT
from voxrelay.stt.model import MODEL_RE, PROVIDER_RE, SpeechToText


def validate_stt_names(stt: SpeechToText) -> None:
    """`ConfigError` if the provider's `provider` or `model` is a name `transcripts` would refuse.

    The table's CHECKs (`PROVIDER_RE`, `MODEL_RE`) would reject the row only after the provider
    call was made and paid for, losing its transcript; checked here, a bad `STT_MODEL` stops the
    worker before any connection or call. The message names the variable, never the value.
    """
    if PROVIDER_RE.match(stt.provider) is None:
        raise ConfigError("STT_PROVIDER is not an allowed provider name")
    if MODEL_RE.match(stt.model) is None:
        raise ConfigError("STT_MODEL is not an allowed model name")


def _local_stt(settings: Settings) -> LocalSTT:
    try:
        return LocalSTT(settings.local_whisper_model)
    except ValueError:  # the message is fixed; the offending value is not echoed
        raise ConfigError("LOCAL_WHISPER_MODEL is not an allowed model size") from None


def build_stt(settings: Settings) -> SpeechToText:
    """The speech-to-text provider `STT_PROVIDER` names, checked (`validate_stt_names`).

    - `groq`: `GroqSTT(GROQ_API_KEY, STT_MODEL)`. Without a key the provider still exists and
      every transcribe attempt fails `permanent` `auth` before any request, so each recording is
      visibly `failed(transcribe, auth)` and `reprocess` fixes them once the key is set.
    - `local`: `LocalSTT(LOCAL_WHISPER_MODEL)`; faster-whisper loads on first use, and a build
      without the `local-stt` extra fails each job `permanent` `stt_provider_unavailable`.
    - `fake`: the scripted fake (offline demo and tests; it does not retain the audio it is sent,
      see `FakeSTT`). A transcript any provider stores is as permanent as any other: a later real
      run never replaces it (`docker compose down -v` first).
    """
    stt: SpeechToText
    if settings.stt_provider == "fake":
        stt = FakeSTT(keep_audio=False)  # a worker keeps no audio bytes in memory
    elif settings.stt_provider == "groq":
        stt = GroqSTT(settings.groq_api_key, settings.stt_model)
    else:
        stt = _local_stt(settings)
    validate_stt_names(stt)
    return stt


def build_name_detector(settings: Settings) -> NameDetector:
    """The person-name detector `LLM_PROVIDER` names.

    - `groq`: `GroqNameDetector(GroqChat(GROQ_API_KEY), LLM_NAME_MODEL)`. Without a key the
      detector still exists and every mask attempt fails `permanent` `auth` before any request.
      `LLM_NAME_MODEL` is checked against `MODEL_RE` here: `ConfigError` before any connection.
    - `fake`: finds no names itself (names come from patterns only). The masked text it leads to
      is permanent: a later real run never recomputes it (`docker compose down -v` first).
    - `demo`: the same detector as `fake` (the compose drills; see `DemoIntentExtractor`).
    """
    if settings.llm_provider in ("fake", "demo"):
        return FakeNameDetector()
    if MODEL_RE.match(settings.llm_name_model) is None:
        raise ConfigError("LLM_NAME_MODEL is not an allowed model name")
    return GroqNameDetector(GroqChat(settings.groq_api_key), settings.llm_name_model)


def build_intent_extractor(settings: Settings) -> IntentExtractor:
    """The intent extractor `LLM_PROVIDER` names.

    - `groq`: `GroqIntentExtractor(GroqChat(GROQ_API_KEY), LLM_MODEL)`. Without a key it still
      exists and every extract attempt fails `permanent` `auth` before any request. `LLM_MODEL`
      is checked against `MODEL_RE` here: `ConfigError` before any connection.
    - `fake`: reports no meeting and no complaint.
    - `demo`: a constant next-week window and a synthetic complaint for every call, whatever the
      text (drills only; not a rule-based fallback). Like `fake`, it needs no model name.
    """
    if settings.llm_provider == "demo":
        return DemoIntentExtractor()
    if settings.llm_provider == "fake":
        return FakeIntentExtractor()
    if MODEL_RE.match(settings.llm_model) is None:
        raise ConfigError("LLM_MODEL is not an allowed model name")
    return GroqIntentExtractor(GroqChat(settings.groq_api_key), settings.llm_model)


def build_crm_client(settings: Settings) -> CrmClient:
    """The CRM client for `CRM_BASE_URL`, throttled by the shared Postgres limiter.

    Nothing connects here: the limiter opens a short `voxrelay_app` connection per request slot, and
    the app password is only read then. A URL the limiter cannot use as a resource key is a
    `ConfigError` (the message names the variable, never the value).
    """
    try:
        resource = crm_resource(settings.crm_base_url)
    except ValueError:
        raise ConfigError("CRM_BASE_URL is not usable") from None

    def open_connection() -> Connection[TupleRow]:
        return connect(settings.app_dsn())

    return CrmClient(settings.crm_base_url, PostgresRateLimiter(open_connection, resource))


def _close(resource: object) -> None:
    close = getattr(resource, "close", None)
    if callable(close):
        close()


def close_registry(registry: Registry) -> None:
    """Release what the handlers hold: the providers' and the CRM's HTTP connection pools.

    A provider without a `close` (the fakes, the local model) is skipped. Called once, by the
    process that built the registry, after its worker has stopped.
    """
    for handler in registry.values():
        if isinstance(handler, TranscribeStep):
            _close(handler.stt)
        elif isinstance(handler, MaskStep):
            _close(handler.names)
        elif isinstance(handler, ExtractStep):
            _close(handler.extractor)
        elif isinstance(handler, CrmSyncStep):
            _close(handler.client)


def build_registry(
    settings: Settings, *, audio_base_dir: Path = DEFAULT_AUDIO_BASE_DIR
) -> Registry:
    """The step handlers a worker can run, keyed by `Step`.

    Steps: `transcribe` with the provider `STT_PROVIDER` names (see `build_stt`), `mask` with the
    detector `LLM_PROVIDER` names (see `build_name_detector`), `extract` with the extractor it
    names (see `build_intent_extractor`) and `crm_sync` with the CRM client for `CRM_BASE_URL`
    (see `build_crm_client`). The first two need `TRANSCRIPT_KEY` and raise `ConfigError`
    without it, as they do for a provider or model name that would be refused later: all before
    the worker opens a connection (the CRM client connects only when it sends). Nothing is faked
    here.
    """
    stt = build_stt(settings)
    cipher = TranscriptCipher.from_settings(settings)
    names = build_name_detector(settings)
    extractor = build_intent_extractor(settings)
    return {
        Step.TRANSCRIBE: TranscribeStep(stt, cipher, audio_base_dir),
        Step.MASK: MaskStep(names, cipher),
        Step.EXTRACT: ExtractStep(extractor),
        Step.CRM_SYNC: CrmSyncStep(build_crm_client(settings)),
    }
