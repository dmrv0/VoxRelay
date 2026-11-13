"""Task 3.1: a pure builder of synthetic WAV files (silence only, never real audio).

`wav_bytes` writes a canonical RIFF/WAVE file; the knobs exist to produce the broken shapes the
preflight must catch (a header that declares more audio than the file holds, a non-PCM format, a
malformed `fmt ` chunk, odd-sized chunks ...). `chunk` and `riff` build files by hand for shapes
the knobs cannot express (a `data` chunk before `fmt `).
"""

import struct
from collections.abc import Sequence
from typing import Final

EXTENSIBLE: Final = 0xFFFE
_GUID_TAIL: Final = b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
PCM_SUBFORMAT: Final = b"\x01\x00" + _GUID_TAIL
FLOAT_SUBFORMAT: Final = b"\x03\x00" + _GUID_TAIL
_EXTENSIBLE_FMT_BYTES: Final = 40


def chunk(chunk_id: bytes, payload: bytes) -> bytes:
    """One RIFF chunk: id, little-endian size, payload and the pad byte an odd size needs."""
    pad = b"\x00" if len(payload) % 2 else b""
    return chunk_id + struct.pack("<I", len(payload)) + payload + pad


def riff(*chunks: bytes, form: bytes = b"WAVE") -> bytes:
    """A RIFF container of `form` holding `chunks` (the RIFF size field is exact)."""
    body = form + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def fmt_payload(  # noqa: PLR0913 - one keyword per header field
    *,
    channels: int = 2,
    sample_rate: int = 8000,
    bits: int = 16,
    audio_format: int = 1,
    block_align: int | None = None,
    extensible_subformat: bytes | None = None,
    fmt_size: int = 16,
) -> bytes:
    """The payload of a `fmt ` chunk, cut or zero-padded to `fmt_size` bytes."""
    align = channels * bits // 8 if block_align is None else block_align
    payload = struct.pack(
        "<HHIIHH", audio_format, channels, sample_rate, sample_rate * align, align, bits
    )
    if audio_format == EXTENSIBLE:
        subformat = PCM_SUBFORMAT if extensible_subformat is None else extensible_subformat
        payload += struct.pack("<HHI", 22, bits, 3) + subformat
        fmt_size = max(fmt_size, _EXTENSIBLE_FMT_BYTES)
    return payload[:fmt_size].ljust(fmt_size, b"\x00")


def wav_bytes(  # noqa: PLR0913 - one keyword per header field
    *,
    channels: int = 2,
    sample_rate: int = 8000,
    bits: int = 16,
    seconds: float = 1.0,
    audio_format: int = 1,
    declared_data_bytes: int | None = None,
    total_bytes: int | None = None,
    chunks_before_data: Sequence[tuple[bytes, bytes]] = (),
    extensible_subformat: bytes | None = None,
    fmt_size: int = 16,
    block_align: int | None = None,
) -> bytes:
    """A synthetic WAV of `seconds` of silence.

    `declared_data_bytes` overrides the data chunk's size field; `total_bytes` cuts or zero-pads the
    finished file to that length; `chunks_before_data` are `(id, payload)` pairs placed between
    `fmt ` and `data`; `block_align` overrides the (correct) block alignment of the header.
    """
    align = channels * bits // 8 if block_align is None else block_align
    data_len = round(seconds * sample_rate) * (channels * bits // 8)
    fmt = fmt_payload(
        channels=channels,
        sample_rate=sample_rate,
        bits=bits,
        audio_format=audio_format,
        block_align=align,
        extensible_subformat=extensible_subformat,
        fmt_size=fmt_size,
    )
    declared = data_len if declared_data_bytes is None else declared_data_bytes
    pad = b"\x00" if data_len % 2 else b""
    data = b"data" + struct.pack("<I", declared) + bytes(data_len) + pad
    extra = [chunk(chunk_id, payload) for chunk_id, payload in chunks_before_data]
    content = riff(chunk(b"fmt ", fmt), *extra, data)
    if total_bytes is None:
        return content
    return content[:total_bytes].ljust(total_bytes, b"\x00")
