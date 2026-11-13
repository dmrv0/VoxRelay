"""Idempotent manifest ingest: one `recordings` row per manifest entry, never more.

Design (docs/tasks/13-ingest.md):
- `load_manifest` parses `manifest.json` strictly (unknown fields, naive timestamps, malformed
  ids and duplicate `(tenant_id, id)` are all errors). `ingest_manifest` validates everything
  (audio paths, tenants) before it writes anything, then inserts one row per entry in its own
  tenant transaction, so re-running adds nothing.
- Every recording is its own recording. `audio_sha256` and `size_bytes` are an integrity baseline
  for a later preflight (the file changed since ingest); they are never a lookup, dedupe or cache
  key, and an existing row is never updated. A missing audio file keeps the row with NULL hash and
  size (the pipeline fails it later, visibly) instead of aborting the whole ingest.
- Every recording also gets its one queue job (`ensure_job`), in the same transaction as the
  recording row, for new and existing recordings alike: none is ever left without a job, and an
  existing job (failed, running, done) is never reset by a re-ingest.
- Errors and logs carry codes, ids and counts only; never file contents, names or numbers.
"""

import errno
import hashlib
import os
import re
import stat
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Annotated, Final, Self
from uuid import UUID

from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    model_validator,
)

from voxrelay.db.tenancy import TENANT_ID_RE, tenant_exists, tenant_tx
from voxrelay.logging import get_logger
from voxrelay.queue.jobs import ensure_job
from voxrelay.queue.model import Step
from voxrelay.stt.model import LANGUAGE_PATTERN

CHUNK_BYTES: Final = 1024 * 1024
# `\z`, not `$`: be explicit that a trailing newline is not part of a valid id.
_EXTERNAL_ID_PATTERN: Final = r"^[A-Za-z0-9_-]{1,64}\z"
# The only text of a validation location that may reach an error message: a plain field name.
_LOCATION_NAME: Final = re.compile(r"[A-Za-z0-9_]{1,64}")

log = get_logger(__name__)


class IngestError(Exception):
    """The manifest cannot be ingested. `code` is a fixed identifier; the message holds no data.

    Codes: `invalid_manifest`, `unknown_tenant`, `unsafe_path`. The optional detail says where:
    a field location and validation type (`recordings.3.recorded_at (timezone_aware)`), the
    entry's `file` field (`recordings.3.file`) or a tenant id; never a manifest value.
    """

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


def _check_tenant_id(value: str) -> str:
    if TENANT_ID_RE.match(value) is None:
        raise ValueError("invalid tenant id")
    return value


TenantId = Annotated[str, AfterValidator(_check_tenant_id)]
ExternalId = Annotated[str, Field(pattern=_EXTERNAL_ID_PATTERN)]
NonEmpty = Annotated[str, Field(min_length=1)]
# Strict: only an ISO-8601 string with an offset; a bare number (epoch seconds) is not a timestamp.
RecordedAt = Annotated[AwareDatetime, Field(strict=True)]


class ManifestTenant(BaseModel):
    """A tenant the manifest declares. Tenants come from migrations; ingest only checks them."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: TenantId
    name: str


class ManifestRecording(BaseModel):
    """One recording entry. `file` is relative to the manifest's directory."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: ExternalId
    tenant_id: TenantId
    file: NonEmpty
    # A language the `transcripts` table accepts (its CHECK), so a later INSERT cannot fail on it.
    language: Annotated[str, Field(pattern=LANGUAGE_PATTERN)]
    channel: NonEmpty
    recorded_at: RecordedAt


class Manifest(BaseModel):
    """The whole `manifest.json`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tenants: list[ManifestTenant]
    recordings: list[ManifestRecording]

    @model_validator(mode="after")
    def _external_ids_are_unique_per_tenant(self) -> Self:
        seen: set[tuple[str, str]] = set()
        for rec in self.recordings:
            key = (rec.tenant_id, rec.id)
            if key in seen:
                raise ValueError("duplicate recording id")
            seen.add(key)
        return self


@dataclass(frozen=True)
class FileFacts:
    """Integrity baseline of an audio file; both `None` when the file is missing."""

    sha256_hex: str | None
    size_bytes: int | None


@dataclass(frozen=True)
class IngestResult:
    """How many entries were new and how many already had a row."""

    inserted: int
    existing: int

    @classmethod
    def from_flags(cls, inserted_flags: Iterable[bool]) -> Self:
        """Tally one flag per entry: `True` = a row was inserted, `False` = it already existed."""
        flags = list(inserted_flags)
        inserted = sum(flags)
        return cls(inserted=inserted, existing=len(flags) - inserted)


def _location_part(part: str | int) -> str:
    """A list index or a plain field name as is; anything else (e.g. an unknown key) is hidden."""
    if isinstance(part, int) or _LOCATION_NAME.fullmatch(part):
        return str(part)
    return "<field>"


def _describe(error: ValidationError) -> str:
    """Location and type of the first validation error, without the offending value."""
    first = error.errors(include_url=False, include_context=False, include_input=False)[0]
    where = ".".join(_location_part(part) for part in first["loc"]) or "document"
    return f"{where} ({first['type']})"


def load_manifest(path: Path) -> Manifest:
    """Read and validate a manifest file. Raises `IngestError("invalid_manifest")`."""
    try:
        raw = path.read_bytes()
    except OSError:
        raise IngestError("invalid_manifest", "file unreadable") from None
    try:
        return Manifest.model_validate_json(raw)
    except ValidationError as exc:
        raise IngestError("invalid_manifest", _describe(exc)) from None


def resolve_audio_path(base_dir: Path, file: str) -> Path:
    """Resolve a manifest `file` inside `base_dir`; the target need not exist yet.

    Absolute paths, `..` escapes and symlinks that leave `base_dir` raise
    `IngestError("unsafe_path")`, as does a path that is `base_dir` itself. A symlink that stays
    inside `base_dir` is followed: audio files go through `locate_audio`, which refuses it.
    """
    if PurePath(file).is_absolute():
        raise IngestError("unsafe_path")
    try:
        base = base_dir.resolve()
        resolved = (base / file).resolve()
    except (OSError, RuntimeError, ValueError):  # symlink loop, NUL byte, ...
        raise IngestError("unsafe_path") from None
    if base not in resolved.parents:
        raise IngestError("unsafe_path")
    return resolved


def locate_audio(base_dir: Path, file: str) -> Path:
    """`resolve_audio_path`, and no symlink anywhere on the way (`IngestError("unsafe_path")`).

    `resolve_audio_path` follows symlinks and only checks where the result lands, so a link inside
    `base_dir` (to another recording, say) would pass and the no-follow open would then see the
    link's target instead. An audio path must be what it says it is: the resolved path has to equal
    the lexical one (`base_dir/file` with `.`, `..` and doubled slashes folded), which fails for a
    symlink in the final name or in any directory above it. Used by ingest and the transcribe step.
    """
    resolved = resolve_audio_path(base_dir, file)
    if resolved != base_dir.resolve() / os.path.normpath(file):
        raise IngestError("unsafe_path")
    return resolved


def _open_audio(path: Path) -> int | None:
    """Open `path` read-only without following a final symlink or blocking; `None` if absent.

    `O_NONBLOCK` keeps a named pipe (or device) from hanging the open. A symlink at open time,
    even one planning did not see, raises `IngestError("unsafe_path")`: it is never followed.
    """
    try:
        return os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise IngestError("unsafe_path") from None
        raise


def open_audio_nofollow(path: Path) -> int | None:
    """The no-follow open, shared with the transcribe step so both look at a file the same way.

    A read-only descriptor for `path`, or `None` if nothing is there; a symlink raises
    `IngestError("unsafe_path")`. The caller closes the descriptor and checks it is a regular file.
    """
    return _open_audio(path)


def file_facts(path: Path) -> FileFacts:
    """Stream `path` in 1 MiB chunks and return its SHA-256 and size.

    `(None, None)` if there is no regular file: missing, a directory, a named pipe or a device.
    A symlink raises `IngestError("unsafe_path")`. Hash and size come from the same pass over the
    same open file, so they always describe the same bytes.
    """
    descriptor = _open_audio(path)
    if descriptor is None:
        return FileFacts(None, None)
    digest = hashlib.sha256()
    size = 0
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return FileFacts(None, None)
        while chunk := os.read(descriptor, CHUNK_BYTES):
            digest.update(chunk)
            size += len(chunk)
    finally:
        os.close(descriptor)
    return FileFacts(digest.hexdigest(), size)


_INSERT_RECORDING: Final = """
INSERT INTO recordings (tenant_id, external_id, file_path, audio_sha256, size_bytes,
                        recorded_at, language, channel)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (tenant_id, external_id) DO NOTHING
RETURNING id
"""
_SELECT_RECORDING: Final = "SELECT id FROM recordings WHERE tenant_id = %s AND external_id = %s"


def upsert_recording(
    conn: Connection[TupleRow],
    tenant_id: str,
    rec: ManifestRecording,
    facts: FileFacts,
    *,
    initial_step: Step = Step.TRANSCRIBE,
) -> tuple[UUID, bool]:
    """Insert `rec` for `tenant_id` unless it exists; return `(recording id, inserted?)`.

    One `tenant_tx` per call, which also creates the recording's job at `initial_step` unless it
    has one (`Step.DONE` makes a finished job that is never claimed). An existing row is left
    exactly as it is (it keeps the hash it was ingested with), and so is an existing job. If the
    job cannot be created the recording is not stored either. Raises `ValueError` if `rec`
    belongs to a different tenant than `tenant_id`.
    """
    if rec.tenant_id != tenant_id:
        raise ValueError("recording belongs to another tenant")
    with tenant_tx(conn, tenant_id) as scoped:
        row = scoped.execute(
            _INSERT_RECORDING,
            (
                tenant_id,
                rec.id,
                rec.file,
                facts.sha256_hex,
                facts.size_bytes,
                rec.recorded_at,
                rec.language,
                rec.channel,
            ),
        ).fetchone()
        inserted = row is not None
        if row is None:
            row = scoped.execute(_SELECT_RECORDING, (tenant_id, rec.id)).fetchone()
        if row is None:  # fail closed: a conflicting row that cannot be read back
            raise RuntimeError("recording row vanished after a conflict")
        recording_id: UUID = row[0]
        ensure_job(scoped, tenant_id, recording_id, step=initial_step)
    if inserted:
        log.info("ingest.recording_inserted", extra={"tenant_id": tenant_id, "external_id": rec.id})
    return recording_id, inserted


def require_tenants(conn: Connection[TupleRow], tenant_ids: Iterable[str]) -> None:
    """Raise `IngestError("unknown_tenant")` unless every tenant exists (none is created here)."""
    for tenant_id in sorted(set(tenant_ids)):
        if not tenant_exists(conn, tenant_id):
            raise IngestError("unknown_tenant", tenant_id)  # passed TENANT_ID_RE: safe to show


def _at_file(error: IngestError, index: int) -> IngestError:
    """The same error, located at the `file` field of entry `index` (no manifest value)."""
    return IngestError(error.code, f"recordings.{index}.file")


def _plan(manifest: Manifest, base_dir: Path) -> list[tuple[ManifestRecording, Path]]:
    """Pair every entry with its audio path; an unsafe path (a symlink too) rejects the manifest."""
    plan: list[tuple[ManifestRecording, Path]] = []
    for index, rec in enumerate(manifest.recordings):
        try:
            plan.append((rec, locate_audio(base_dir, rec.file)))
        except IngestError as exc:
            raise _at_file(exc, index) from None
    return plan


def _ingest_one(conn: Connection[TupleRow], index: int, rec: ManifestRecording, path: Path) -> bool:
    try:
        facts = file_facts(path)
    except IngestError as exc:  # a symlink appeared after planning
        raise _at_file(exc, index) from None
    if facts.sha256_hex is None:
        extra = {"tenant_id": rec.tenant_id, "external_id": rec.id, "error_code": "audio_missing"}
        log.warning("ingest.audio_missing", extra=extra)
    _, inserted = upsert_recording(conn, rec.tenant_id, rec, facts)
    return inserted


def _tenant_ids(manifest: Manifest) -> set[str]:
    declared = {tenant.id for tenant in manifest.tenants}
    return declared | {rec.tenant_id for rec in manifest.recordings}


def ingest_manifest(conn: Connection[TupleRow], manifest: Manifest, base_dir: Path) -> IngestResult:
    """Insert one row per manifest entry that has none; return the new and existing counts.

    Paths and tenants are validated for the whole manifest first: on `IngestError` nothing has
    been written. Entries are then inserted one transaction each, so an interrupted run is simply
    finished by running it again.
    """
    plan = _plan(manifest, base_dir)
    require_tenants(conn, _tenant_ids(manifest))
    result = IngestResult.from_flags(
        _ingest_one(conn, index, rec, path) for index, (rec, path) in enumerate(plan)
    )
    log.info("ingest.completed", extra={"inserted": result.inserted, "existing": result.existing})
    return result
