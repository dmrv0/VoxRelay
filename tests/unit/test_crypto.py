"""Task 3.1: AES-256-GCM sealing of raw transcripts (voxrelay.crypto), pure and key-safe."""

import base64
from uuid import UUID

import pytest
from pydantic import SecretStr

from voxrelay.config import ConfigError, Settings
from voxrelay.crypto import CryptoError, Sealed, TranscriptCipher, transcript_aad

TEST_KEY = bytes(range(32))
MARKER = "SENTETIKMARKERQX"
RECORDING = UUID(int=1)
AAD = transcript_aad("demo", RECORDING)
NONCES = 200
NONCE_BYTES = 12


def _cipher() -> TranscriptCipher:
    return TranscriptCipher("k1", TEST_KEY)


def _flip(data: bytes) -> bytes:
    return bytes([data[0] ^ 0x01]) + data[1:]


def test_seal_open_round_trip() -> None:
    sealed = _cipher().seal(b"synthetic", AAD)

    assert len(sealed.nonce) == NONCE_BYTES
    assert len(sealed.ciphertext) == 9 + 16
    assert sealed.key_id == "k1"
    assert _cipher().open(sealed, AAD) == b"synthetic"


def test_ciphertext_hides_plaintext() -> None:
    sealed = _cipher().seal(f"x {MARKER} y".encode(), AAD)

    assert MARKER.encode() not in sealed.ciphertext


def test_nonce_is_fresh_per_seal() -> None:
    cipher = _cipher()

    sealed = [cipher.seal(b"same", AAD) for _ in range(NONCES)]

    assert len({item.nonce for item in sealed}) == NONCES
    assert sealed[0].ciphertext != sealed[1].ciphertext
    fixed = TranscriptCipher("k1", TEST_KEY, random_bytes=lambda n: b"\x00" * n)
    assert fixed.seal(b"same", AAD).nonce == b"\x00" * 12


def test_wrong_aad_key_or_tamper_fails_closed() -> None:
    sealed = _cipher().seal(b"synthetic", AAD)
    attempts = [
        (_cipher(), sealed, transcript_aad("demo", UUID(int=2))),
        (_cipher(), sealed, transcript_aad("acme", RECORDING)),
        (_cipher(), sealed, transcript_aad("demo", RECORDING, "masked")),
        (TranscriptCipher("k1", bytes(32)), sealed, AAD),
        (_cipher(), Sealed("k1", sealed.nonce, _flip(sealed.ciphertext)), AAD),
        (_cipher(), Sealed("k1", _flip(sealed.nonce), sealed.ciphertext), AAD),
    ]

    for cipher, item, aad in attempts:
        with pytest.raises(CryptoError) as excinfo:
            cipher.open(item, aad)
        assert excinfo.value.code == "decrypt_failed"
        assert str(excinfo.value) == "decrypt_failed"
        assert excinfo.value.__cause__ is None
        assert excinfo.value.__suppress_context__


def test_unknown_key_id_rejected() -> None:
    sealed = _cipher().seal(b"synthetic", AAD)

    with pytest.raises(CryptoError) as excinfo:
        _cipher().open(Sealed("k0", sealed.nonce, sealed.ciphertext), AAD)

    assert excinfo.value.code == "unknown_key_id"
    assert str(excinfo.value) == "unknown_key_id"


def test_aad_layout() -> None:
    assert transcript_aad("demo", UUID(int=1)) == (
        b"voxrelay:transcript:v1\x00demo\x0000000000-0000-0000-0000-000000000001\x00raw"
    )
    assert transcript_aad("acme", UUID(int=1)) != transcript_aad("demo", UUID(int=1))
    assert transcript_aad("demo", UUID(int=2)) != transcript_aad("demo", UUID(int=1))
    assert transcript_aad("demo", UUID(int=1), "masked").endswith(b"\x00masked")


@pytest.mark.parametrize(
    ("tenant", "purpose"),
    [
        ("ACME", "raw"),
        ("lu\x00ron", "raw"),
        ("demo", "RAW"),
        ("demo", ""),
        ("demo", "a" * 17),
    ],
)
def test_aad_rejects_bad_parts_without_echoing_them(tenant: str, purpose: str) -> None:
    with pytest.raises(ValueError) as excinfo:
        transcript_aad(tenant, RECORDING, purpose)

    message = str(excinfo.value)
    for value in (tenant, purpose):
        assert not value or value not in message


@pytest.mark.parametrize(
    ("key_id", "key"),
    [
        ("k1", bytes(31)),
        ("k1", bytes(33)),
        ("", TEST_KEY),
        ("k 1", TEST_KEY),
        ("k1\n", TEST_KEY),
        ("k" * 65, TEST_KEY),
    ],
)
def test_cipher_validation(key_id: str, key: bytes) -> None:
    with pytest.raises(ValueError):
        TranscriptCipher(key_id, key)


def test_cipher_and_sealed_repr_hide_secrets() -> None:
    cipher = _cipher()
    sealed = cipher.seal(b"synthetic", AAD)

    text = repr(cipher)

    assert "k1" in text
    assert TEST_KEY.hex() not in text
    assert base64.b64encode(TEST_KEY).decode() not in text
    assert cipher.key_id == "k1"
    assert repr(sealed.ciphertext) not in repr(sealed)
    assert repr(sealed.nonce) not in repr(sealed)


def test_from_settings(clean_settings_env: pytest.MonkeyPatch) -> None:
    key = SecretStr(base64.b64encode(TEST_KEY).decode())

    cipher = TranscriptCipher.from_settings(Settings(transcript_key=key, transcript_key_id="k7"))

    assert cipher.key_id == "k7"
    assert cipher.open(cipher.seal(b"synthetic", AAD), AAD) == b"synthetic"
    with pytest.raises(ConfigError, match="TRANSCRIPT_KEY"):
        TranscriptCipher.from_settings(Settings(transcript_key=None))
    with pytest.raises(ConfigError):
        TranscriptCipher.from_settings(Settings(transcript_key=key, transcript_key_id="bad id"))
