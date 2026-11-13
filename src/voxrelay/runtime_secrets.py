"""Write the runtime secrets files once, so `docker compose up` works without a `.env`.

Run by the one-shot compose service `secrets` (as root, on three named volumes). The admin file
holds all four secrets (the superuser password, both role passwords and the transcript encryption
key); the app file holds only the two the application containers need (`APP_DB_PASSWORD`,
`TRANSCRIPT_KEY`), so a compromised worker cannot read the superuser password; the api file holds
only `API_DB_PASSWORD`, so the read-only API sees neither of those. Existing files are never
replaced and never regenerated: the database and the encrypted transcripts depend on these values
staying the same across restarts. A missing file is completed from the admin file (an existing
admin file wins), so volumes from before the api file existed upgrade in place.
Values are never printed or logged.
"""

import base64
import os
import secrets
import sys
import tempfile
from pathlib import Path

DEFAULT_ADMIN_PATH = Path("/run/voxrelay-secrets-admin/runtime.env")
DEFAULT_APP_PATH = Path("/run/voxrelay-secrets-app/runtime.env")
DEFAULT_API_PATH = Path("/run/voxrelay-secrets-api/runtime.env")
ADMIN_PATH_ENV = "VOXRELAY_SECRETS_ADMIN_FILE"
APP_PATH_ENV = "VOXRELAY_SECRETS_APP_FILE"
API_PATH_ENV = "VOXRELAY_SECRETS_API_FILE"
APP_UID = 10001
SECRET_KEYS = ("POSTGRES_PASSWORD", "APP_DB_PASSWORD", "API_DB_PASSWORD", "TRANSCRIPT_KEY")
APP_KEYS = ("APP_DB_PASSWORD", "TRANSCRIPT_KEY")
API_FILE_KEYS = ("API_DB_PASSWORD",)
PASSWORD_BYTES = 24  # 48 hex characters, like scripts/init-env.sh
KEY_BYTES = 32
OWNER_READ_ONLY = 0o400


def _generate() -> dict[str, str]:
    values = {key: secrets.token_hex(PASSWORD_BYTES) for key in SECRET_KEYS}
    values["TRANSCRIPT_KEY"] = base64.b64encode(secrets.token_bytes(KEY_BYTES)).decode("ascii")
    return values


def parse_env_file(path: Path) -> dict[str, str]:
    """Read `KEY=value` lines; blank, comment and malformed lines are skipped."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and key and not key.startswith("#"):
            values[key] = value
    return values


def _write_once(path: Path, values: dict[str, str]) -> bool:
    """Create `path` with `values` if it is absent; return True if this call created it.

    Written to a unique temp file in the same directory, then hard-linked into place: the link
    fails if the file already exists, so a concurrent writer can never be overwritten and readers
    never see a partial file. A temp file left by a crash has another name, so it blocks nothing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{key}={value}\n" for key, value in values.items())
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            if os.geteuid() == 0:
                os.fchown(handle.fileno(), APP_UID, APP_UID)
            os.fchmod(handle.fileno(), OWNER_READ_ONLY)
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


def _subset(admin_values: dict[str, str], keys: tuple[str, ...]) -> dict[str, str]:
    missing = [key for key in keys if not admin_values.get(key)]
    if missing:
        raise ValueError(f"admin secrets file lacks {', '.join(missing)}")
    return {key: admin_values[key] for key in keys}


def _complete(path: Path, admin_path: Path, keys: tuple[str, ...]) -> bool:
    """Create `path` from the admin file's `keys` if it is absent; True if this call created it."""
    if path.exists():
        return False
    return _write_once(path, _subset(parse_env_file(admin_path), keys))


def ensure_runtime_env(admin_path: Path, app_path: Path, api_path: Path) -> tuple[bool, bool, bool]:
    """Make sure all three files exist; return (admin, app, api) created by this call.

    The admin file is the source of truth. Missing admin file: generate all four secrets, except
    that secrets already in an existing app or api file are kept. Missing app or api file: copy its
    secrets from the admin file. If a concurrent run wins the admin file, its values are used.
    """
    admin_created = False
    if not admin_path.exists():
        values = _generate()
        for existing, keys in ((app_path, APP_KEYS), (api_path, API_FILE_KEYS)):
            if existing.exists():
                values.update(_subset(parse_env_file(existing), keys))
        admin_created = _write_once(admin_path, values)
    app_created = _complete(app_path, admin_path, APP_KEYS)
    api_created = _complete(api_path, admin_path, API_FILE_KEYS)
    return admin_created, app_created, api_created


def _state(created: bool) -> str:
    return "created" if created else "kept"


def main() -> int:
    admin_path = Path(os.environ.get(ADMIN_PATH_ENV) or DEFAULT_ADMIN_PATH)
    app_path = Path(os.environ.get(APP_PATH_ENV) or DEFAULT_APP_PATH)
    api_path = Path(os.environ.get(API_PATH_ENV) or DEFAULT_API_PATH)
    admin_created, app_created, api_created = ensure_runtime_env(admin_path, app_path, api_path)
    sys.stderr.write(
        f"runtime secrets: admin file {_state(admin_created)}, app file {_state(app_created)}, "
        f"api file {_state(api_created)}\n"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
