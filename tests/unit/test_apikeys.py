"""Task 1.3: API key generation and hashing (pure; no database)."""

import hashlib
import re

from voxrelay.apikeys import NewApiKey, generate_api_key, hash_api_key

KEY_RE = re.compile(r"^vxr_[A-Za-z0-9_-]{43}$")
PREFIX_LENGTH = 12
HASH_BYTES = 32
KEY_COUNT = 100
# FIPS 180-2 test vector for the input "abc".
SHA256_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_generated_key_format() -> None:
    key = generate_api_key()

    assert isinstance(key, NewApiKey)
    assert KEY_RE.match(key.plaintext)
    assert key.key_hash == hashlib.sha256(key.plaintext.encode("utf-8")).digest()
    assert len(key.key_hash) == HASH_BYTES
    assert key.prefix == key.plaintext[:PREFIX_LENGTH]
    assert len({generate_api_key().plaintext for _ in range(KEY_COUNT)}) == KEY_COUNT
    assert key.plaintext not in repr(key)


def test_hash_api_key_known_vector() -> None:
    assert hash_api_key("abc") == bytes.fromhex(SHA256_ABC)


def test_hash_api_key_matches_generated_hash() -> None:
    key = generate_api_key()

    assert hash_api_key(key.plaintext) == key.key_hash
