"""Command line entry point: `python -m voxrelay.cli <command>`.

Commands:
- `ingest [--manifest PATH] [--seed-acme]`: one `recordings` row per manifest entry (idempotent).
  `--seed-acme` also needs `TRANSCRIPT_KEY` (it stores sealed, masked synthetic transcripts).
- `create-api-key TENANT`: print a new API key once on stdout; only its SHA-256 is stored.
- `worker [--worker-id ID] [--lease-seconds N] [--heartbeat-seconds S] [--poll-seconds S]
  [--audio-base-dir PATH]`: run the step runner until SIGTERM / SIGINT (the step in progress
  finishes first), then exit 0. Manifest audio paths are relative to `--audio-base-dir` (`/app`).
- `status TENANT [EXTERNAL_ID ...] [--json]`: every recording with its step, state, attempts, last
  error and next run (a table, or JSON).
- `reprocess TENANT (EXTERNAL_ID ... | --all-failed)`: put failed jobs back on their failed step;
  one line per id on stdout, exit 2 if any id was rejected.
- `reprocess TENANT --from-step STEP (EXTERNAL_ID ... | --all)`: rewind failed or done jobs to an
  earlier step (`mask`, `extract`, `crm_sync`; never `transcribe`, a stored transcript is not
  transcribed again), e.g. to mask again after the masker changed.

Always connects as `voxrelay_app` (`Settings.app_dsn()`), never with the admin credentials. Logs are
JSON on stderr, so stdout carries user output only (the key, the status table, the reprocess
lines). Exit codes: 0 ok, 2 the request was rejected (`IngestError`, `ApiKeyError`, `JobsError`:
bad manifest, unsafe path, unknown tenant; usage errors; an invalid worker config; a reprocess id
that was refused), 1 anything else (a configuration error or invalid settings, which also print
`error: <SETTING> ...` on stderr, naming the setting and never its value; database; a worker crash;
unexpected). Neither logs nor errors ever contain the key.
"""

import argparse
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from psycopg import Connection
from psycopg.rows import TupleRow
from pydantic import ValidationError

from voxrelay.apikeys import ApiKeyError, create_api_key
from voxrelay.config import ConfigError, Settings, load_settings
from voxrelay.crypto import TranscriptCipher
from voxrelay.db.connect import connect
from voxrelay.ingest import IngestError, ingest_manifest, load_manifest
from voxrelay.logging import configure_logging, get_logger
from voxrelay.queue.claim import DEFAULT_LEASE_SECONDS
from voxrelay.queue.heartbeat import DEFAULT_HEARTBEAT_SECONDS
from voxrelay.queue.jobs import (
    REWIND_STEPS,
    JobsError,
    ReprocessResult,
    job_status,
    reprocess,
    reprocess_all_failed,
    rewind,
    rewind_all,
)
from voxrelay.queue.model import Step
from voxrelay.queue.render import render_status, status_json
from voxrelay.queue.worker import (
    DEFAULT_POLL_SECONDS,
    WorkerConfig,
    default_worker_id,
    install_stop_signals,
    run_worker,
)
from voxrelay.seed import seed_acme
from voxrelay.steps import build_registry, close_registry
from voxrelay.steps.transcribe import DEFAULT_AUDIO_BASE_DIR

EXIT_OK: Final = 0
EXIT_FAILED: Final = 1
EXIT_REJECTED: Final = 2

DEFAULT_MANIFEST: Final = "/app/manifest.json"

# Named explicitly: under `python -m` __name__ is "__main__", which would leave the `voxrelay` tree.
log = get_logger("voxrelay.cli")


class _InvalidSettings(Exception):
    """`Settings()` refused the environment. `names` are setting names only, never values."""

    def __init__(self, names: tuple[str, ...]) -> None:
        super().__init__("invalid settings")
        self.names = names


class _Rejected(Exception):
    """The request is refused before any work starts. `code` is a fixed identifier."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m voxrelay.cli", description="VoxRelay pipeline commands."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="insert one recording row per manifest entry")
    ingest.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    ingest.add_argument("--seed-acme", action="store_true", help="also seed the acme demo tenant")
    key = commands.add_parser("create-api-key", help="print a new API key for a tenant, once")
    key.add_argument("tenant")
    worker = commands.add_parser("worker", help="run the step runner until SIGTERM")
    worker.add_argument("--worker-id", help="default: <hostname>-<pid>")
    worker.add_argument("--lease-seconds", type=int, default=DEFAULT_LEASE_SECONDS)
    worker.add_argument("--heartbeat-seconds", type=float, default=DEFAULT_HEARTBEAT_SECONDS)
    worker.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    worker.add_argument(
        "--audio-base-dir",
        type=Path,
        default=DEFAULT_AUDIO_BASE_DIR,
        help="directory the manifest's audio paths are relative to",
    )
    status = commands.add_parser("status", help="show every recording's step, state and error")
    status.add_argument("tenant")
    status.add_argument("external_ids", nargs="*", metavar="EXTERNAL_ID")
    status.add_argument("--json", action="store_true", help="print JSON instead of a table")
    again = commands.add_parser("reprocess", help="put failed jobs back on their failed step")
    again.add_argument("tenant")
    again.add_argument("external_ids", nargs="*", metavar="EXTERNAL_ID")
    again.add_argument("--all-failed", action="store_true", help="every failed job of the tenant")
    again.add_argument(
        "--from-step",
        choices=[step.value for step in REWIND_STEPS],
        help="rewind failed or done jobs to this step instead of resuming",
    )
    again.add_argument("--all", action="store_true", help="with --from-step: every eligible job")
    return parser


def _check_reprocess_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    ids = bool(args.external_ids)
    if args.from_step is None:
        if args.all or args.all_failed == ids:
            parser.error("reprocess needs EXTERNAL_ID... or --all-failed, not both")
    elif args.all_failed or args.all == ids:
        parser.error("reprocess --from-step needs EXTERNAL_ID... or --all, not both")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse `argv`; a usage error exits 2 (argparse prints a fixed usage message on stderr)."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "reprocess":
        _check_reprocess_args(parser, args)
    return args


def _run_ingest(settings: Settings, manifest_path: Path, *, seed: bool) -> None:
    manifest = load_manifest(manifest_path)  # fails before any connection is opened
    # The seed seals its transcripts: the key is needed (and checked) before the first insert.
    cipher = TranscriptCipher.from_settings(settings) if seed else None
    with connect(settings.app_dsn()) as conn:
        ingest_manifest(conn, manifest, manifest_path.resolve().parent)
        if cipher is not None:
            seed_acme(conn, cipher)


def _run_create_api_key(settings: Settings, tenant_id: str) -> None:
    with connect(settings.app_dsn()) as conn:
        key = create_api_key(conn, tenant_id)
    # User output, not a log: the one place the plaintext leaves the process, after the commit.
    sys.stdout.write(key.plaintext + "\n")
    sys.stdout.flush()


def _worker_config(args: argparse.Namespace) -> WorkerConfig:
    """The worker's config from the flags; checked before any connection is opened."""
    try:
        return WorkerConfig(
            args.worker_id if args.worker_id is not None else default_worker_id(),
            lease_seconds=args.lease_seconds,
            heartbeat_seconds=args.heartbeat_seconds,
            poll_seconds=args.poll_seconds,
        )
    except ValueError:
        raise _Rejected("invalid_worker_config") from None


def _run_worker(settings: Settings, args: argparse.Namespace) -> None:
    config = _worker_config(args)
    registry = build_registry(settings, audio_base_dir=args.audio_base_dir)  # before any connection
    try:
        dsn = settings.app_dsn()
        stop = threading.Event()
        install_stop_signals(stop)

        def open_connection() -> Connection[TupleRow]:
            return connect(dsn)

        run_worker(open_connection, registry, config, stop)
    finally:
        close_registry(registry)  # the provider's HTTP pool, whether the worker stopped or crashed


def _run_status(settings: Settings, args: argparse.Namespace) -> None:
    with connect(settings.app_dsn()) as conn:
        rows = job_status(conn, args.tenant, args.external_ids)
    text = status_json(rows) if args.json else render_status(rows)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def _reprocess_line(result: ReprocessResult) -> str:
    if result.reprocessed:
        return f"{result.external_id} reprocessed step={result.step}"
    if result.state is not None:
        return f"{result.external_id} rejected {result.reason} state={result.state}"
    return f"{result.external_id} rejected {result.reason}"


def _reprocess(conn: Connection[TupleRow], args: argparse.Namespace) -> list[ReprocessResult]:
    if args.from_step is not None:
        step = Step(args.from_step)
        if args.all:
            return rewind_all(conn, args.tenant, step)
        return rewind(conn, args.tenant, args.external_ids, step)
    if args.all_failed:
        return reprocess_all_failed(conn, args.tenant)
    return reprocess(conn, args.tenant, args.external_ids)


def _run_reprocess(settings: Settings, args: argparse.Namespace) -> int:
    with connect(settings.app_dsn()) as conn:
        results = _reprocess(conn, args)
    empty = "no failed jobs" if args.from_step is None else "no matching jobs"
    lines = [_reprocess_line(result) for result in results] or [empty]
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()
    return EXIT_REJECTED if any(not result.reprocessed for result in results) else EXIT_OK


def _invalid_setting_names(exc: ValidationError) -> tuple[str, ...]:
    """The environment variable names `exc` is about, in order, never anything it was given.

    Only a top-level field of `Settings` is named (its upper-cased name is the variable's); the
    error's input, message and any nested location are not read, so no value can reach stderr.
    """
    locations = exc.errors(include_url=False, include_context=False, include_input=False)
    names = (
        str(error["loc"][0]).upper()
        for error in locations
        if error["loc"] and error["loc"][0] in Settings.model_fields
    )
    return tuple(dict.fromkeys(names)) or ("CONFIGURATION",)


def _load_settings() -> Settings:
    try:
        return load_settings()
    except ValidationError as exc:
        raise _InvalidSettings(_invalid_setting_names(exc)) from None


def _dispatch(args: argparse.Namespace) -> int:
    settings = _load_settings()
    configure_logging(settings.log_level)
    if args.command == "ingest":
        _run_ingest(settings, args.manifest, seed=args.seed_acme)
    elif args.command == "create-api-key":
        _run_create_api_key(settings, args.tenant)
    elif args.command == "worker":
        _run_worker(settings, args)
    elif args.command == "status":
        _run_status(settings, args)
    else:
        return _run_reprocess(settings, args)
    return EXIT_OK


def _config_failed(messages: Sequence[str], error_class: str) -> int:
    """Say what is wrong with the configuration (names only) and log the failure."""
    for message in messages:
        sys.stderr.write(f"error: {message}\n")
    log.error("cli.failed", extra={"error_class": error_class})
    return EXIT_FAILED


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the process exit code (argparse exits itself on a usage error)."""
    configure_logging()
    args = _parse_args(argv)
    try:
        return _dispatch(args)
    except (IngestError, ApiKeyError, JobsError, _Rejected) as exc:
        log.error("cli.rejected", extra={"error_code": exc.code})
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_REJECTED
    except ConfigError as exc:
        # The message names the setting, never its value (see `voxrelay.config`): without it a
        # worker that Docker keeps restarting would give the operator nothing to fix.
        return _config_failed([str(exc)], "ConfigError")
    except _InvalidSettings as exc:
        return _config_failed([f"{name} is invalid" for name in exc.names], "ValidationError")
    except Exception as exc:  # last resort: the type is logged, the message never is
        log.error("cli.failed", extra={"error_class": type(exc).__name__})
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
