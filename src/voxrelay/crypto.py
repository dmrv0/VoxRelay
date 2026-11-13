"""AES-256-GCM sealing of raw transcripts (Task 3.1).

A raw transcript is the only place a call's words are stored unmasked, so it never goes into the
database in the clear: `TranscriptCipher.seal` encrypts it under the one active key and returns the
pieces the `transcripts` row stores: the `key_id`, a fresh random nonce and the ciphertext (which
ends in its GCM tag).

- The AAD binds a ciphertext to its tenant, recording and purpose (`transcript_aad`), so a row moved
  to another recording, another tenant or another column fails to open instead of decrypting.
- A nonce is 12 random bytes per seal, never derived from the content and never reused.
- One key is active (`TRANSCRIPT_KEY` / `TRANSCRIPT_KEY_ID`). A row sealed under another `key_id`
  fails closed with `CryptoError("unknown_key_id")`: there is no keyring yet.
- Nothing here echoes a key, a plaintext or an AAD: error messages are the fixed codes below,
  `repr` shows the key id only, and a failed `open` raises `from None` (the library's own error
  carries nothing useful and no data, but the chain is cut anyway).
"""

import base64
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final, Self
from uuid import UUID

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from voxrelay.config import ConfigError, Settings
from voxrelay.db.tenancy import TENANT_ID_RE

NONCE_BYTES: Final = 12
KEY_BYTES: Final = 32
# `\Z`, not `$`: Python's `$` also matches before a trailing newline.
KEY_ID_RE: Final = re.compile(r"^[A-Za-z0-9._-]{1,64}\Z")
AAD_PREFIX: Final = b"voxrelay:transcript:v1\x00"

DECRYPT_FAILED: Final = "decrypt_failed"
UNKNOWN_KEY_ID: Final = "unknown_key_id"

_PURPOSE_RE: Final = re.compile(r"^[a-z]{1,16}\Z")


class CryptoError(Exception):
    """A sealed value cannot be opened. `code` is `decrypt_failed` or `unknown_key_id`.

    `str(exc)` is the code: the message never holds key material, plaintext or an AAD.
    """

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Sealed:
    """What the `transcripts` row stores: the key id, the nonce and the ciphertext with its tag."""

    key_id: str
    nonce: bytes = field(repr=False)
    ciphertext: bytes = field(repr=False)


def transcript_aad(tenant_id: str, recording_id: UUID, purpose: str = "raw") -> bytes:
    """The associated data of a transcript ciphertext (PLAN section 5, layout fixed by a test).

    `b"voxrelay:transcript:v1\\x00" + tenant_id + b"\\x00" + recording_id + b"\\x00" + purpose`.
    A tenant id never contains a NUL byte (`TENANT_ID_RE`), so the parts cannot run into each
    other. Raises `ValueError` (never echoing the value) for a malformed tenant id or purpose.
    """
    if TENANT_ID_RE.match(tenant_id) is None:
        raise ValueError("invalid tenant id")
    if _PURPOSE_RE.match(purpose) is None:
        raise ValueError("invalid purpose")
    parts = (tenant_id, str(recording_id), purpose)
    return AAD_PREFIX + b"\x00".join(part.encode("ascii") for part in parts)


class TranscriptCipher:
    """AES-256-GCM under one named key. The key is held privately and never shown by `repr`."""

    def __init__(
        self,
        key_id: str,
        key: bytes,
        *,
        random_bytes: Callable[[int], bytes] = os.urandom,
    ) -> None:
        """`ValueError` unless `key_id` matches `KEY_ID_RE` and `key` is exactly 32 bytes."""
        if KEY_ID_RE.match(key_id) is None:
            raise ValueError("invalid key id")
        if len(key) != KEY_BYTES:
            raise ValueError("invalid key length")
        self._key_id = key_id
        self._aead = AESGCM(key)
        self._random_bytes = random_bytes

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """The cipher for the configured key; `ConfigError` names the variable that is wrong."""
        if settings.transcript_key is None:
            raise ConfigError("TRANSCRIPT_KEY is not set")
        if KEY_ID_RE.match(settings.transcript_key_id) is None:
            raise ConfigError("TRANSCRIPT_KEY_ID is invalid")
        key = base64.b64decode(settings.transcript_key.get_secret_value(), validate=True)
        return cls(settings.transcript_key_id, key)

    def __repr__(self) -> str:
        return f"TranscriptCipher(key_id={self._key_id!r})"

    @property
    def key_id(self) -> str:
        return self._key_id

    def seal(self, plaintext: bytes, aad: bytes) -> Sealed:
        """Encrypt `plaintext` bound to `aad` under a fresh random nonce."""
        nonce = self._random_bytes(NONCE_BYTES)
        if len(nonce) != NONCE_BYTES:  # a wrong-sized nonce would be rejected by the table later
            raise ValueError("nonce source returned the wrong size")
        return Sealed(self._key_id, nonce, self._aead.encrypt(nonce, plaintext, aad))

    def open(self, sealed: Sealed, aad: bytes) -> bytes:
        """Decrypt `sealed`; `CryptoError` for another key id, another AAD or any tampering."""
        if sealed.key_id != self._key_id:
            raise CryptoError(UNKNOWN_KEY_ID)
        try:
            return self._aead.decrypt(sealed.nonce, sealed.ciphertext, aad)
        except (InvalidTag, ValueError):  # ValueError: a nonce length AES-GCM refuses to take
            raise CryptoError(DECRYPT_FAILED) from None
