"""The read-only, tenant-scoped HTTP API (Task 7.1), served by uvicorn as `voxrelay_api`.

Per request: open one connection, resolve the Bearer key to its tenant (outside a transaction),
run every read of the request inside one `tenant_tx` (row-level security does the filtering), and
close the connection. The tenant comes from the key only: no query, path or header parameter is
read for it. Errors are fixed constants that never echo input. One `api.request` event is logged
per request with the route template (never the raw path), status code, tenant and duration.
"""

import time
from collections.abc import Awaitable, Callable, Iterator
from typing import Annotated, Final

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from psycopg import Connection
from psycopg.rows import TupleRow

from voxrelay.api import queries
from voxrelay.api.auth import parse_bearer, tenant_for_key
from voxrelay.api.schemas import (
    ComplaintList,
    MeetingList,
    RecordingDetailOut,
    RecordingList,
    TranscriptOut,
)
from voxrelay.config import load_settings
from voxrelay.db.tenancy import tenant_tx
from voxrelay.logging import configure_logging, get_logger

CONNECT_TIMEOUT_S: Final = 5
MS_PER_S: Final = 1000
HTTP_UNAUTHORIZED: Final = 401
HTTP_NOT_FOUND: Final = 404
HTTP_UNAVAILABLE: Final = 503
HTTP_ERROR: Final = 500

log = get_logger(__name__)

Connect = Callable[[], Connection[TupleRow]]
NextCall = Callable[[Request], Awaitable[Response]]
SessionDependency = Callable[[Request], Iterator[Connection[TupleRow]]]


def _unauthorized() -> HTTPException:
    return HTTPException(HTTP_UNAUTHORIZED, "unauthorized", headers={"WWW-Authenticate": "Bearer"})


def _not_found() -> HTTPException:
    return HTTPException(HTTP_NOT_FOUND, "not_found")


def _connect_from_environment() -> Connect:
    """The server's connector: also installs the JSON log handler (uvicorn imports the app after
    it has set up its own logging, so this runs last)."""
    settings = load_settings()
    configure_logging(settings.log_level)
    dsn = settings.api_dsn()

    def connect() -> Connection[TupleRow]:
        return psycopg.connect(dsn, autocommit=True, connect_timeout=CONNECT_TIMEOUT_S)

    return connect


def _internal_error() -> JSONResponse:
    return JSONResponse({"detail": "internal_error"}, status_code=HTTP_ERROR)


def _database_error(_request: Request, error: Exception) -> JSONResponse:
    """A database failure: a constant body (the error text may hold the DSN or a user name) and
    only the exception class in the log. No connection or server (`OperationalError`) is a 503;
    any other database error is a bug of ours, a 500."""
    log.error("api.db_error", extra={"error_class": type(error).__name__})
    if isinstance(error, psycopg.OperationalError):
        return JSONResponse({"detail": "unavailable"}, status_code=HTTP_UNAVAILABLE)
    return _internal_error()


def _unexpected_error(_request: Request, _error: Exception) -> JSONResponse:
    """Any other exception: a JSON body instead of the server's plain-text one (it is still
    re-raised to the server, whose logger emits only the JSON `exc_type`)."""
    return _internal_error()


def _is_unsafe_id(external_id: str) -> bool:
    """A NUL byte cannot be sent to Postgres (it raises): such an id cannot exist (a 404)."""
    return "\x00" in external_id


def _log_request(request: Request, status_code: int, started: float) -> None:
    route = request.scope.get("route")
    log.info(
        "api.request",
        extra={
            "route": getattr(route, "path", None),
            "status_code": status_code,
            "tenant_id": getattr(request.state, "tenant_id", None),
            "duration_ms": round((time.monotonic() - started) * MS_PER_S, 1),
        },
    )


async def _log_requests(request: Request, call_next: NextCall) -> Response:
    started = time.monotonic()
    try:
        response = await call_next(request)
    except Exception:
        _log_request(request, HTTP_ERROR, started)
        raise
    _log_request(request, response.status_code, started)
    return response


def _session_dependency(
    open_connection: Connect,
) -> Callable[[Request], Iterator[Connection[TupleRow]]]:
    """The per-request dependency: connect, authenticate, then yield a tenant-scoped connection."""

    def session(request: Request) -> Iterator[Connection[TupleRow]]:
        key = parse_bearer(request.headers.get("authorization"))
        if key is None:
            raise _unauthorized()  # no database call for a missing or malformed header
        conn = open_connection()
        try:
            tenant = tenant_for_key(conn, key)
            if tenant is None:
                raise _unauthorized()
            request.state.tenant_id = tenant
            with tenant_tx(conn, tenant) as scoped:
                yield scoped
        finally:
            conn.close()

    return session


def _add_routes(app: FastAPI, session: SessionDependency) -> None:
    Db = Annotated[Connection[TupleRow], Depends(session)]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/recordings")
    def recordings(db: Db) -> RecordingList:
        return RecordingList(items=queries.list_recordings(db))

    @app.get("/recordings/{external_id}")
    def recording(external_id: str, db: Db) -> RecordingDetailOut:
        found = None if _is_unsafe_id(external_id) else queries.get_recording(db, external_id)
        if found is None:
            raise _not_found()
        return found

    @app.get("/recordings/{external_id}/transcript")
    def transcript(external_id: str, db: Db) -> TranscriptOut:
        if _is_unsafe_id(external_id) or not queries.recording_exists(db, external_id):
            raise _not_found()
        found = queries.get_transcript(db, external_id)
        if found is None:
            raise HTTPException(HTTP_NOT_FOUND, "transcript_not_available")
        return found

    @app.get("/meetings")
    def meetings(db: Db) -> MeetingList:
        return MeetingList(items=queries.list_meetings(db))

    @app.get("/complaints")
    def complaints(db: Db) -> ComplaintList:
        return ComplaintList(items=queries.list_complaints(db))


def create_app(connect: Connect | None = None) -> FastAPI:
    """Build the app. `connect` opens a `voxrelay_api` connection (default: from the env)."""
    open_connection = connect if connect is not None else _connect_from_environment()
    app = FastAPI(title="voxrelay", docs_url=None, redoc_url=None, openapi_url=None)
    app.router.redirect_slashes = False
    app.middleware("http")(_log_requests)
    app.add_exception_handler(psycopg.Error, _database_error)
    app.add_exception_handler(Exception, _unexpected_error)
    _add_routes(app, _session_dependency(open_connection))
    return app
