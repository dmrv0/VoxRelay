"""Task 4.2: httpx errors `GroqChat` does not model leave without the request or the key."""

from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr

from tests.fakes.groq_chat import KEY, chat_recorder
from voxrelay.llm.groq import GroqChat, GroqNameDetector
from voxrelay.llm.model import NameRequest

REQUEST = NameRequest(UUID(int=7), "Merhaba", "tr")
UNMAPPED: list[type[httpx.RequestError]] = [
    httpx.LocalProtocolError,
    httpx.UnsupportedProtocol,
    httpx.DecodingError,
    httpx.TooManyRedirects,
]


@pytest.mark.parametrize("error_type", UNMAPPED)
def test_unmapped_httpx_errors_leave_without_the_request_or_the_key(
    error_type: type[httpx.RequestError],
) -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        raise error_type(f"Illegal header value b'Bearer {KEY}'", request=request)

    recorder = chat_recorder()
    recorder.default = fail
    detector = GroqNameDetector(GroqChat(SecretStr(KEY), transport=recorder.transport()))

    with pytest.raises(error_type) as excinfo:
        detector.detect_names(REQUEST)

    error = excinfo.value
    assert KEY not in str(error)
    assert KEY not in repr(error)
    assert KEY not in repr(error.args)
    assert error.__cause__ is None
    assert error.__context__ is None
    with pytest.raises(RuntimeError):  # the request, and with it the headers, is not attached
        _ = error.request
