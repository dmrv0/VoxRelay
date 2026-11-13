"""Task 3.1 (builder): the nonce-source guard and a malformed stored nonce in `voxrelay.crypto`."""

from uuid import UUID

import pytest

from voxrelay.crypto import CryptoError, Sealed, TranscriptCipher, transcript_aad

KEY = bytes(range(32))
AAD = transcript_aad("demo", UUID(int=1))
SHORT_NONCE_BYTES = 4


def test_a_nonce_source_of_the_wrong_size_is_refused_before_encrypting() -> None:
    cipher = TranscriptCipher("k1", KEY, random_bytes=lambda n: bytes(n - 1))

    with pytest.raises(ValueError, match="wrong size"):
        cipher.seal(b"synthetic", AAD)


@pytest.mark.parametrize("nonce_bytes", [0, SHORT_NONCE_BYTES, 129])
def test_a_stored_nonce_the_cipher_cannot_take_fails_closed(nonce_bytes: int) -> None:
    cipher = TranscriptCipher("k1", KEY)
    good = cipher.seal(b"synthetic", AAD)

    with pytest.raises(CryptoError) as excinfo:
        cipher.open(Sealed("k1", bytes(nonce_bytes), good.ciphertext), AAD)

    assert excinfo.value.code == "decrypt_failed"
    assert excinfo.value.__cause__ is None
