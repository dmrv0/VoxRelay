"""What the Groq speech-to-text and chat clients share: the base URL and the key rule."""

import re
from typing import Final

from pydantic import SecretStr

GROQ_BASE_URL: Final = "https://api.groq.com/openai/v1"
# A header value of printable ASCII only (no space, no control character, no non-ASCII): anything
# else would make the HTTP stack raise an error that quotes the whole `Authorization` header.
_KEY_RE: Final = re.compile(r"[\x21-\x7e]{1,512}")


def groq_key_usable(api_key: SecretStr | None) -> bool:
    """True if `api_key` can be sent as a bearer token without the HTTP stack echoing it."""
    return api_key is not None and _KEY_RE.fullmatch(api_key.get_secret_value()) is not None
