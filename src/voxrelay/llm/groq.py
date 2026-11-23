"""Name detection and intent extraction through Groq's OpenAI-compatible chat endpoint.

One request per chunk (names) or per recording (intent): strict `json_schema` output,
`temperature` 0, low reasoning effort. The model sees pre-masked text only. Failures become the
queue's error classes (`voxrelay.httpx_errors`)
and carry only status numbers and fixed codes, never anything the provider sent:

- a missing or unusable key is `permanent` `auth` and no request is sent (see `groq_common`);
- the system prompt is the one of the request's language pack (`pack_for(language).code`); a
  language no pack serves is `permanent` `language_unsupported` and no request is sent;
- 429 is `rate_limited` and honours `retry-after`, with no retry inside the step; 401/403 are
  `permanent` `auth`; 408/5xx `transient`; other 4xx `permanent`;
- a transport failure is `transient` (an LLM call has no side effect but tokens); one httpx does
  not model is replaced by a fresh exception with a fixed message, as in `GroqSTT`;
- content that is not a valid reply model, a status that is neither 200 nor an error, and HTTP
  400 (Groq's answer when strict output fails the schema) are repaired by sending the same request
  again, up to `REPAIR_TRIES` times; then `permanent` `llm_bad_response`.

No raised error has a cause or a context: httpx errors carry the request and its headers.
"""

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, Final

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from voxrelay.groq_common import GROQ_BASE_URL, groq_key_usable
from voxrelay.httpx_errors import status_step_error, transport_step_error
from voxrelay.llm.extract_model import (
    EXTRACTION_JSON_SCHEMA,
    EXTRACTION_SCHEMA_NAME,
    CallExtraction,
    ExtractRequest,
    extraction_prompt,
)
from voxrelay.llm.model import (
    NAMES_JSON_SCHEMA,
    NAMES_SCHEMA_NAME,
    NameRequest,
    NamesReply,
    names_prompt,
)
from voxrelay.pii.lang import (
    LANGUAGE_UNSUPPORTED,
    LANGUAGE_UNSUPPORTED_MESSAGE,
    UnsupportedLanguage,
    pack_for,
)
from voxrelay.queue.errors import PermanentError

CHAT_PATH: Final = "/chat/completions"
DEFAULT_NAME_MODEL: Final = "openai/gpt-oss-20b"
DEFAULT_EXTRACT_MODEL: Final = "openai/gpt-oss-120b"
MAX_COMPLETION_TOKENS: Final = 1024
EXTRACT_MAX_COMPLETION_TOKENS: Final = 2048
REPAIR_TRIES: Final = 2
LLM_TIMEOUT: Final = httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)
BAD_RESPONSE_CODE: Final = "llm_bad_response"
_BAD_RESPONSE_MESSAGE: Final = "unexpected llm response"
_UNEXPECTED_TRANSPORT_MESSAGE: Final = "unexpected llm transport error"
_HTTP_OK: Final = 200
_HTTP_BAD_REQUEST: Final = 400
_FIRST_ERROR_STATUS: Final = 400
_LAST_ERROR_STATUS: Final = 599


def _utc_now() -> datetime:
    return datetime.now(UTC)


class GroqChat:
    """A minimal JSON-mode chat client; no request is made at construction."""

    def __init__(
        self,
        api_key: SecretStr | None,
        *,
        base_url: str = GROQ_BASE_URL,
        transport: httpx.BaseTransport | None = None,
        timeout: httpx.Timeout = LLM_TIMEOUT,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self._api_key = api_key
        self._key_is_usable = groq_key_usable(api_key)
        self._clock = clock
        self._client = httpx.Client(
            base_url=base_url, transport=transport, timeout=timeout, follow_redirects=False
        )

    def close(self) -> None:
        """Release the HTTP connection pool."""
        self._client.close()

    def complete_json(  # noqa: PLR0913 - one keyword per field of the request body
        self,
        *,
        model: str,
        system: str,
        user: str,
        schema_name: str,
        schema: Mapping[str, Any],
        max_completion_tokens: int,
    ) -> str | None:
        """The first choice's content, or `None` if the answer has none; errors are `StepError`s."""
        if self._api_key is None:
            raise PermanentError("auth", "llm api key not set")
        if not self._key_is_usable:
            raise PermanentError("auth", "llm api key invalid")
        body = {
            "model": model,
            "temperature": 0,
            "reasoning_effort": "low",
            "max_completion_tokens": max_completion_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        response = self._post(self._api_key, body)
        status = response.status_code
        if _FIRST_ERROR_STATUS <= status <= _LAST_ERROR_STATUS:
            raise status_step_error(response, self._clock())
        return _content(response) if status == _HTTP_OK else None

    def _post(self, api_key: SecretStr, body: Mapping[str, Any]) -> httpx.Response:
        """Send the request; whatever httpx raises is replaced and raised after the `except`."""
        try:
            return self._client.post(
                CHAT_PATH,
                headers={"Authorization": f"Bearer {api_key.get_secret_value()}"},
                json=body,
            )
        except httpx.HTTPError as exc:
            step_error = (
                transport_step_error(exc, is_write=False)
                if isinstance(exc, httpx.TransportError)
                else None
            )
            error_type = type(exc)
        if step_error is not None:
            raise step_error from None
        raise error_type(_UNEXPECTED_TRANSPORT_MESSAGE) from None


def _content(response: httpx.Response) -> str | None:
    """`choices[0].message.content` if it is a string, else `None` (any malformed body)."""
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None
    return content if isinstance(content, str) else None


def _parse[M: BaseModel](reply: type[M], content: str | None) -> M | None:
    """The validated reply, or `None`; the validation error is dropped, not chained."""
    if content is None:
        return None
    try:
        return reply.model_validate_json(content)
    except ValidationError:
        return None


def _try_once[M: BaseModel](  # noqa: PLR0913 - the request fields plus the reply type
    chat: GroqChat,
    *,
    model: str,
    system: str,
    user: str,
    schema_name: str,
    schema: Mapping[str, Any],
    reply: type[M],
    max_completion_tokens: int,
) -> M | None:
    """One call; `None` means "ask again" (400 or unusable content), other errors propagate."""
    try:
        content = chat.complete_json(
            model=model,
            system=system,
            user=user,
            schema_name=schema_name,
            schema=schema,
            max_completion_tokens=max_completion_tokens,
        )
    except PermanentError as exc:
        if exc.error.code != f"http_{_HTTP_BAD_REQUEST}":
            raise
        return None
    return _parse(reply, content)


def complete_validated[M: BaseModel](  # noqa: PLR0913 - the request fields plus the reply type
    chat: GroqChat,
    *,
    model: str,
    system: str,
    user: str,
    schema_name: str,
    schema: Mapping[str, Any],
    reply: type[M],
    max_completion_tokens: int,
) -> M:
    """A valid `reply`; the same request is repeated up to `REPAIR_TRIES` times, then permanent.

    HTTP 400 and content that does not validate are repaired by asking again; every other
    `StepError` propagates. The final error is `llm_bad_response`, without a cause.
    """
    for _ in range(1 + REPAIR_TRIES):
        parsed = _try_once(
            chat,
            model=model,
            system=system,
            user=user,
            schema_name=schema_name,
            schema=schema,
            reply=reply,
            max_completion_tokens=max_completion_tokens,
        )
        if parsed is not None:
            return parsed
    raise PermanentError(BAD_RESPONSE_CODE, _BAD_RESPONSE_MESSAGE)


def _pack_code(language: str) -> str:
    """The pack code whose prompt `language` gets; `permanent` `language_unsupported` if none.

    The steps refuse such a language before they call; this keeps the adapter from ever sending
    a prompt of another language. The error carries no value and no cause.
    """
    try:
        return pack_for(language).code
    except UnsupportedLanguage:
        pass
    raise PermanentError(LANGUAGE_UNSUPPORTED, LANGUAGE_UNSUPPORTED_MESSAGE)


class _GroqProvider:
    """Shared identity of the Groq-backed providers."""

    def __init__(self, chat: GroqChat, model: str) -> None:
        self._chat = chat
        self._model = model

    def __repr__(self) -> str:
        return f"{type(self).__name__}(provider={self.provider!r}, model={self._model!r})"

    @property
    def provider(self) -> str:
        return "groq"

    @property
    def model(self) -> str:
        return self._model

    def close(self) -> None:
        """Close the chat client."""
        self._chat.close()


class GroqNameDetector(_GroqProvider):
    """`NameDetector` over `GroqChat`: strict JSON schema, repaired up to `REPAIR_TRIES` times."""

    def __init__(self, chat: GroqChat, model: str = DEFAULT_NAME_MODEL) -> None:
        super().__init__(chat, model)

    def detect_names(self, request: NameRequest) -> tuple[str, ...]:
        """The names in `request.text`; `llm_bad_response` after the repairs are used up."""
        reply = complete_validated(
            self._chat,
            model=self._model,
            system=names_prompt(_pack_code(request.language)),
            user=request.text,
            schema_name=NAMES_SCHEMA_NAME,
            schema=NAMES_JSON_SCHEMA,
            reply=NamesReply,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
        return tuple(reply.names)


class GroqIntentExtractor(_GroqProvider):
    """`IntentExtractor` over `GroqChat`: one strict-schema call per recording, repaired twice."""

    def __init__(self, chat: GroqChat, model: str = DEFAULT_EXTRACT_MODEL) -> None:
        super().__init__(chat, model)

    def extract(self, request: ExtractRequest) -> CallExtraction:
        """The meeting and complaint in `request.text`; `llm_bad_response` after the repairs."""
        return complete_validated(
            self._chat,
            model=self._model,
            system=extraction_prompt(_pack_code(request.language)),
            user=request.text,
            schema_name=EXTRACTION_SCHEMA_NAME,
            schema=EXTRACTION_JSON_SCHEMA,
            reply=CallExtraction,
            max_completion_tokens=EXTRACT_MAX_COMPLETION_TOKENS,
        )
