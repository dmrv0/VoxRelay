"""API authentication: parse the `Authorization` header and resolve the key to its tenant.

The key is never compared in Python and never logged. `resolve_tenant` hashes it (SHA-256) and
asks the database through the SECURITY DEFINER lookup `authenticate_api_key`, which matches the
hash with a unique index; `voxrelay_api` cannot read `api_keys`. Because the hash is not steerable
by an attacker (preimage resistance), a timing difference of that lookup leaks nothing useful, so
no constant-time comparison is needed. A malformed header never reaches the database.
"""

import re
from typing import Final

from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.apikeys import KEY_MARKER, hash_api_key
from voxrelay.db.tenancy import tenant_for_key_hash

MAX_KEY_LENGTH: Final = 256
# `Bearer <key>`: the scheme in any case, exactly one space, a key of URL-safe base64 characters
# (what `generate_api_key` makes) from the marker up to MAX_KEY_LENGTH characters, nothing after it.
# A character class (not `\S`) keeps the match ASCII-only and rejects a trailing newline.
_BEARER: Final = re.compile(
    rf"(?i:bearer) ({re.escape(KEY_MARKER)}[A-Za-z0-9_-]{{1,{MAX_KEY_LENGTH - len(KEY_MARKER)}}})\Z"
)


def parse_bearer(header: str | None) -> str | None:
    """The key from `Bearer <key>`, or `None` for anything else (including no header)."""
    if header is None:
        return None
    match = _BEARER.match(header)
    return None if match is None else match.group(1)


def tenant_for_key(conn: Connection[TupleRow], key: str) -> str | None:
    """The tenant of an already parsed key; `None` if unknown or revoked."""
    return tenant_for_key_hash(conn, hash_api_key(key))


def resolve_tenant(conn: Connection[TupleRow], header: str | None) -> str | None:
    """The tenant of the key in `header`; `None` if absent, malformed, unknown or revoked.

    A header that does not parse makes no database call.
    """
    key = parse_bearer(header)
    return None if key is None else tenant_for_key(conn, key)
