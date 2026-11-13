"""API keys: generation, hashing and storage.

A key is `vxr_` plus 43 URL-safe base64 characters (32 random bytes). Only its SHA-256 is stored
(`api_keys.key_hash`); the plaintext exists in memory long enough to be printed once by the CLI.
`NewApiKey.plaintext` is excluded from `repr()`, and nothing here logs or raises with key material.
"""

import base64
import hashlib
import secrets
from dataclasses import dataclass, field
from typing import Final

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.db.tenancy import TENANT_ID_RE, tenant_exists, tenant_tx
from voxrelay.logging import get_logger

KEY_MARKER: Final = "vxr_"
KEY_BYTES: Final = 32
PREFIX_LENGTH: Final = 12  # marker + 8 characters: enough to recognise a key, useless to guess one

log = get_logger(__name__)


class ApiKeyError(Exception):
    """A key could not be created for the requested tenant. `code` is a fixed identifier.

    Codes: `invalid_tenant` (malformed tenant id), `unknown_tenant` (no such tenant).
    """

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class NewApiKey:
    """A freshly generated key. `repr()` omits the plaintext so it cannot leak through a log."""

    plaintext: str = field(repr=False)
    key_hash: bytes
    prefix: str


def hash_api_key(plaintext: str) -> bytes:
    """SHA-256 of the key's UTF-8 bytes: what `api_keys.key_hash` stores."""
    return hashlib.sha256(plaintext.encode("utf-8")).digest()


def generate_api_key() -> NewApiKey:
    """Draw a new random key from the OS CSPRNG."""
    secret = base64.urlsafe_b64encode(secrets.token_bytes(KEY_BYTES)).rstrip(b"=").decode("ascii")
    plaintext = KEY_MARKER + secret
    return NewApiKey(plaintext, hash_api_key(plaintext), plaintext[:PREFIX_LENGTH])


def create_api_key(conn: Connection[TupleRow], tenant_id: str) -> NewApiKey:
    """Generate a key for `tenant_id` and store its hash; return the key for one-time display.

    The runtime role may INSERT into `api_keys` but not SELECT from it, so the statement has no
    `RETURNING` clause. Raises `ApiKeyError` for a malformed or unknown tenant before inserting.
    """
    if TENANT_ID_RE.match(tenant_id) is None:
        raise ApiKeyError("invalid_tenant")
    if not tenant_exists(conn, tenant_id):
        raise ApiKeyError("unknown_tenant")
    key = generate_api_key()
    with tenant_tx(conn, tenant_id) as scoped:
        scoped.execute(
            "INSERT INTO api_keys (tenant_id, key_hash, prefix) VALUES (%s, %s, %s)",
            (tenant_id, key.key_hash, key.prefix),
        )
    log.info("api_key.created", extra={"tenant_id": tenant_id})
    return key
