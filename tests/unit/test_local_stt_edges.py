"""Task 3.2 (builder's additions): `LocalSTT` edges and the default factory, without the package."""

import sys
import types
from dataclasses import dataclass, field
from uuid import UUID

import pytest

from tests.fakes.wav import wav_bytes
from voxrelay.queue.errors import PermanentError, TransientError
from voxrelay.stt.local import LocalSTT, WhisperModelLike, default_model_factory
from voxrelay.stt.model import SttRequest

REQUEST = SttRequest(UUID(int=4), wav_bytes(seconds=1.0), 1.0, "tr")
MARKER = "SENTETIKMARKERQX"


def _fail_with(error: Exception) -> "_Factory":
    return _Factory(error)


@dataclass
class _Factory:
    error: Exception
    sizes: list[str] = field(default_factory=list)

    def __call__(self, size: str) -> WhisperModelLike:
        self.sizes.append(size)
        raise self.error


def test_default_factory_builds_a_cpu_int8_model(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[tuple[str, str, str]] = []

    class WhisperModel:
        def __init__(self, size: str, *, device: str, compute_type: str) -> None:
            built.append((size, device, compute_type))

    module = types.ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", module)

    model = default_model_factory("tiny")

    assert isinstance(model, WhisperModel)
    assert built == [("tiny", "cpu", "int8")]


def test_default_factory_raises_import_error_without_the_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)  # makes `import` fail

    with pytest.raises(ImportError):
        default_model_factory("tiny")


def test_the_default_factory_is_used_when_none_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)

    with pytest.raises(PermanentError) as excinfo:
        LocalSTT("tiny").transcribe(REQUEST)

    assert excinfo.value.error.code == "stt_provider_unavailable"
    assert excinfo.value.error.message == "local stt not installed"


@pytest.mark.parametrize(
    "failure", [OSError(MARKER), RuntimeError(MARKER), ImportError(MARKER), ValueError(MARKER)]
)
def test_load_failures_carry_fixed_messages_and_no_cause(failure: Exception) -> None:
    with pytest.raises((PermanentError, TransientError)) as excinfo:
        LocalSTT("small", model_factory=_fail_with(failure)).transcribe(REQUEST)

    error = excinfo.value
    assert MARKER not in error.error.message
    assert MARKER not in repr(error)
    assert error.__cause__ is None
    assert error.__suppress_context__


def test_an_unlisted_load_error_propagates_unchanged() -> None:
    with pytest.raises(KeyError):
        LocalSTT("small", model_factory=_fail_with(KeyError("x"))).transcribe(REQUEST)


@pytest.mark.parametrize("size", [".", "..", "-x", ".hidden", "small\n", "a" * 33, "Small", "a/b"])
def test_sizes_that_are_not_one_plain_name_are_refused(size: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        LocalSTT(size)

    assert str(excinfo.value) == "invalid local model size"  # the value is never echoed


def test_repr_shows_provider_and_model_only() -> None:
    assert repr(LocalSTT("small", model_factory=_fail_with(OSError()))) == (
        "LocalSTT(provider='local', model='faster-whisper/small')"
    )


def test_an_unknown_model_size_is_permanent() -> None:
    """faster-whisper raises `ValueError("Invalid model size ...")` for a name it does not know."""
    factory = _fail_with(ValueError(f"Invalid model size {MARKER!r}, expected one of: tiny, base"))

    with pytest.raises(PermanentError) as excinfo:
        LocalSTT("nosuchsize", model_factory=factory).transcribe(REQUEST)

    error = excinfo.value
    assert (error.error.code, error.error.message) == (
        "stt_model_unavailable",
        "local model could not be loaded",
    )
    assert MARKER not in repr(error)
    assert error.__cause__ is None
    assert error.__suppress_context__
    assert factory.sizes == ["nosuchsize"]
